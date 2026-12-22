/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Compressed Binary Prime Archive (.bin) Codec
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   Implements the lossless HFPR v1 compressed binary prime archive format
 *   (100% byte-for-byte compatible with the C++20 v4.0 engine):
 *     - 104-byte little-endian header: magic "HFPR", version=1, flags=1,
 *       reserved=0, n_start, n_end, count, p_first, p_last (u128 LE), and
 *       64-bit FNV-1a integrity checksum over every prime in the archive.
 *     - Payload: ULEB128 variable-length encoding of half-gaps ((p - prev) >> 1)
 *       for odd primes (~1.00 byte per prime, 10x-15x smaller than CSV/TXT).
 *
 * Required Inputs:
 *   - Output path and range bounds [n_start, n_end] for writing, or archive
 *     path + optional CSV/TXT export destination for inspection/decoding.
 *
 * Produced Outputs:
 *   - Self-verifying .bin archives, integrity verification status, console
 *     metadata previews, and lossless .csv / .txt decoded exports.
 * =============================================================================
 */

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const FNV_OFFSET_BASIS: u64 = 14_695_981_039_346_656_037;
const FNV_PRIME: u64 = 1_099_511_628_211;

#[inline(always)]
fn fnv1a_update_u128(mut hash: u64, val: u128) -> u64 {
    for byte in val.to_le_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub struct BinaryArchiveHeader {
    pub version: u32,
    pub flags: u32,
    pub n_start: u128,
    pub n_end: u128,
    pub count: u128,
    pub p_first: u128,
    pub p_last: u128,
    pub checksum: u64,
}

pub struct BinaryPrimeWriter {
    file: File,
    buf: Vec<u8>,
    n_start: u128,
    n_end: u128,
    p_first: u128,
    p_prev: u128,
    written: u128,
    checksum: u64,
    closed: bool,
}

impl BinaryPrimeWriter {
    pub fn create<P: AsRef<Path>>(path: P, n_start: u128, n_end: u128) -> Result<Self, String> {
        let mut file = File::create(path.as_ref())
            .map_err(|e| format!("Failed to open binary archive for writing: {}", e))?;
        file.write_all(&[0u8; 104])
            .map_err(|e| format!("Failed to reserve binary archive header: {}", e))?;
        Ok(Self {
            file,
            buf: Vec::with_capacity(65_536),
            n_start,
            n_end,
            p_first: 0,
            p_prev: 0,
            written: 0,
            checksum: FNV_OFFSET_BASIS,
            closed: false,
        })
    }

    pub fn write_prime(&mut self, p: u128) -> Result<(), String> {
        self.checksum = fnv1a_update_u128(self.checksum, p);
        if self.written == 0 {
            self.p_first = p;
            self.p_prev = p;
            self.written = 1;
            return Ok(());
        }
        let mut encoded = if self.p_prev == 2 {
            p - 2
        } else {
            (p - self.p_prev) >> 1
        };
        while encoded >= 0x80 {
            self.buf.push(((encoded & 0x7F) as u8) | 0x80);
            encoded >>= 7;
        }
        self.buf.push(encoded as u8);
        if self.buf.len() >= 65_000 {
            self.flush_buf()?;
        }
        self.p_prev = p;
        self.written += 1;
        Ok(())
    }

    fn flush_buf(&mut self) -> Result<(), String> {
        if !self.buf.is_empty() {
            self.file
                .write_all(&self.buf)
                .map_err(|e| format!("Failed writing binary archive payload: {}", e))?;
            self.buf.clear();
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64, String> {
        self.finish_inner()
    }

    fn finish_inner(&mut self) -> Result<u64, String> {
        if self.closed {
            return Ok(0);
        }
        self.flush_buf()?;
        let total_bytes = self
            .file
            .seek(SeekFrom::End(0))
            .map_err(|e| format!("Failed seeking binary archive end: {}", e))?;

        let mut hdr = Vec::with_capacity(104);
        hdr.extend_from_slice(b"HFPR");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&self.n_start.to_le_bytes());
        hdr.extend_from_slice(&self.n_end.to_le_bytes());
        hdr.extend_from_slice(&self.written.to_le_bytes());
        hdr.extend_from_slice(&self.p_first.to_le_bytes());
        hdr.extend_from_slice(&self.p_prev.to_le_bytes());
        hdr.extend_from_slice(&self.checksum.to_le_bytes());

        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("Failed seeking binary archive header: {}", e))?;
        self.file
            .write_all(&hdr)
            .map_err(|e| format!("Failed finalizing binary archive header: {}", e))?;
        self.file
            .flush()
            .map_err(|e| format!("Failed flushing binary archive: {}", e))?;
        self.closed = true;
        Ok(total_bytes)
    }
}

impl Drop for BinaryPrimeWriter {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.finish_inner();
        }
    }
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)
        .map_err(|_| "Unexpected EOF while reading binary archive header.".to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)
        .map_err(|_| "Unexpected EOF while reading binary archive header.".to_string())?;
    Ok(u64::from_le_bytes(b))
}

fn read_u128_le<R: Read>(r: &mut R) -> Result<u128, String> {
    let mut b = [0u8; 16];
    r.read_exact(&mut b)
        .map_err(|_| "Unexpected EOF while reading binary archive header.".to_string())?;
    Ok(u128::from_le_bytes(b))
}

pub fn inspect_or_decode_binary_archive(
    bin_path: &str,
    export_path: &str,
    quiet: bool,
) -> Result<bool, String> {
    let file = File::open(bin_path)
        .map_err(|e| format!("Failed to open binary archive {}: {}", bin_path, e))?;
    let file_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut reader = BufReader::with_capacity(65_536, file);

    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|_| "Failed reading binary archive magic header.".to_string())?;
    if &magic != b"HFPR" {
        return Err("Invalid binary archive magic header (expected HFPR).".to_string());
    }

    let version = read_u32_le(&mut reader)?;
    let flags = read_u32_le(&mut reader)?;
    let _reserved = read_u32_le(&mut reader)?;
    if version != 1 || flags != 1 {
        return Err("Unsupported binary archive version or encoding flags.".to_string());
    }

    let hdr = BinaryArchiveHeader {
        version,
        flags,
        n_start: read_u128_le(&mut reader)?,
        n_end: read_u128_le(&mut reader)?,
        count: read_u128_le(&mut reader)?,
        p_first: read_u128_le(&mut reader)?,
        p_last: read_u128_le(&mut reader)?,
        checksum: read_u64_le(&mut reader)?,
    };

    let do_export = !export_path.is_empty();
    let export_csv = export_path.to_ascii_lowercase().ends_with(".csv");
    let mut out_writer = if do_export {
        let out_f = File::create(export_path)
            .map_err(|e| format!("Failed to open decoded output file {}: {}", export_path, e))?;
        let mut bw = BufWriter::with_capacity(65_536, out_f);
        if export_csv {
            writeln!(bw, "index,prime").map_err(|e| format!("Write error: {}", e))?;
        }
        Some(bw)
    } else {
        None
    };

    let mut head_prev: Vec<(u128, u128)> = Vec::with_capacity(5);
    let mut tail_prev: Vec<(u128, u128)> = Vec::with_capacity(5);

    let mut calc_hash = FNV_OFFSET_BASIS;
    let mut cur_p = hdr.p_first;
    let mut cur_idx = hdr.n_start;

    let mut handle_prime = |idx: u128, p: u128| -> Result<(), String> {
        calc_hash = fnv1a_update_u128(calc_hash, p);
        if let Some(ref mut bw) = out_writer {
            if export_csv {
                writeln!(bw, "{},{}", idx, p).map_err(|e| format!("Write error: {}", e))?;
            } else {
                writeln!(bw, "p({}) = {}", idx, p).map_err(|e| format!("Write error: {}", e))?;
            }
        }
        if head_prev.len() < 5 {
            head_prev.push((idx, p));
        }
        if hdr.count - (idx - hdr.n_start) <= 5 {
            tail_prev.push((idx, p));
        }
        Ok(())
    };

    if hdr.count > 0 {
        handle_prime(cur_idx, cur_p)?;
        let mut single_byte = [0u8; 1];

        for _ in 1..hdr.count {
            let mut val = 0u128;
            let mut shift = 0u32;
            loop {
                reader
                    .read_exact(&mut single_byte)
                    .map_err(|_| "Truncated ULEB128 stream inside binary archive.".to_string())?;
                let byte = single_byte[0];
                val |= ((byte & 0x7F) as u128) << shift;
                if (byte & 0x80) == 0 {
                    break;
                }
                shift += 7;
                if shift >= 128 {
                    return Err("Corrupted ULEB128 varint in binary archive.".to_string());
                }
            }
            cur_p = if cur_p == 2 {
                2 + val
            } else {
                cur_p + (val << 1)
            };
            cur_idx += 1;
            handle_prime(cur_idx, cur_p)?;
        }
    }

    if let Some(mut bw) = out_writer {
        bw.flush().map_err(|e| format!("Flush error: {}", e))?;
    }

    let ok = (calc_hash == hdr.checksum) && (cur_p == hdr.p_last);

    if !quiet {
        let bpp = if hdr.count > 0 {
            (file_bytes as f64) / (hdr.count as f64)
        } else {
            0.0
        };
        println!("------------------------------------------------------------");
        println!(
            "Archive  : {} ({} bytes | {:.2} bytes/prime)",
            bin_path, file_bytes, bpp
        );
        println!(
            "Range    : [{}, {}] ({} primes)",
            hdr.n_start, hdr.n_end, hdr.count
        );
        println!("First    : p({}) = {}", hdr.n_start, hdr.p_first);
        println!("Last     : p({}) = {}", hdr.n_end, hdr.p_last);
        println!(
            "Checksum : 0x{:016x}  {}",
            hdr.checksum,
            if ok {
                "[VERIFIED OK]"
            } else {
                "[CORRUPTED / MISMATCH!]"
            }
        );
        if do_export {
            println!("Decoded  : {}", export_path);
        }
        if !head_prev.is_empty() {
            println!("Preview  :");
            for &(idx, p) in &head_prev {
                println!("  p({}) = {}", idx, p);
            }
            if hdr.count > 10 {
                println!("  ...");
            }
            if hdr.count > 5 {
                let last_head = head_prev.last().map(|&(i, _)| i).unwrap_or(0);
                for &(idx, p) in &tail_prev {
                    if idx > last_head {
                        println!("  p({}) = {}", idx, p);
                    }
                }
            }
        }
        println!("------------------------------------------------------------");
    }

    Ok(ok)
}
