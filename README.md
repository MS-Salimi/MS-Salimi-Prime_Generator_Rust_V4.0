# Prime Generator (`H_Fast` v4.0.0 — Native Rust Portable Edition)
<p align="left">
  <a href="https://github.com/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0/releases/latest/download/Prime_Generator.exe">
    <img src="https://img.shields.io/badge/Download-Prime__Generator.exe-166534?style=for-the-badge&logo=windows&logoColor=white" alt="Download Prime_Generator.exe">
  </a>
  <a href="https://github.com/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0/releases/latest">
    <img src="https://img.shields.io/github/v/release/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0?style=for-the-badge&logo=github&label=Latest%20Release&color=1B365D" alt="Latest Release">
  </a>
  <a href="https://github.com/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0/releases">
    <img src="https://img.shields.io/github/downloads/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0/total?style=for-the-badge&label=Downloads&color=2B7A78" alt="Total Downloads">
  </a>
  <img src="https://img.shields.io/badge/Platform-Windows%20x64%20Portable-0078D6?style=for-the-badge&logo=windows&logoColor=white" alt="Windows x64 Portable">
</p>

> **Quick Download (Windows 64-bit, Zero-DLL):** Click [**Download Prime_Generator.exe**](https://github.com/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0/releases/latest/download/Prime_Generator.exe) to get the latest portable executable directly, or visit the [**Releases page**](https://github.com/MS-Salimi/MS-Salimi-Prime_Generator_Rust_V4.0/releases/latest) for the `.zip` bundle and `SHA256SUMS.txt`.

### Windows SmartScreen Notice & Integrity Verification

Because `Prime_Generator.exe` is an open-source release and is not signed with a commercial code-signing certificate, Windows Defender SmartScreen may display a **"Windows protected your PC"** prompt on first launch.

All official binaries are built transparently and automatically from this repository's source code via **GitHub Actions**. To run the application:

1. Click **More info** in the SmartScreen dialog, then click **Run anyway**.
2. *(Optional)* To prevent the prompt in future runs, right-click `Prime_Generator.exe` → **Properties** → check **Unblock** → **Apply**.

#### Verify SHA-256 Checksum

Before running the executable, you can verify that your download matches the official hash published in `SHA256SUMS.txt` using PowerShell:

```powershell
Get-FileHash .\Prime_Generator.exe -Algorithm SHA256
Get-Content .\SHA256SUMS.txt

> **Developer:** `MS_Salimi` | **Version:** `4.0.0` | **Build Date:** `2026-12-22`  
> **Architecture:** 128-Bit Pure-Integer $O(x^{1/3}\log^2 x)$ Gourdon / Deleglise–Rivat Engine with **Runtime AVX-512 / AVX2 / Scalar SIMD Dispatch** & **Rayon Multithreading**

**Prime Generator** (`Prime_Generator.exe`) is a standalone, zero-DLL native Rust implementation of the exact, unconditional `H_Fast(n)` prime-counting and $n$-th prime engine. Built for effortless distribution on **64-bit Windows** (as well as Linux and macOS), a single portable executable automatically detects the host CPU's SIMD capabilities at runtime—dispatching to **512-bit AVX-512 (`VPOPCNTDQ` + `BMI2`)**, **256-bit AVX2**, or **portable 64-bit scalar**—without requiring MinGW, `libgomp`, or any Visual C++ Redistributable DLLs.

---

## Key Features

- **Single Zero-DLL Portable Windows Executable (`Prime_Generator.exe`):** Statically links the Windows CRT (`+crt-static`) with an embedded multi-resolution application icon (`assets/Prime_Generator.ico`) and full Windows PE VersionInfo properties (`ProductName = Prime Generator`, `CompanyName = MS_Salimi`, `Version = 4.0.0`, `Build Date = 2026-12-22`).
- **Automatic Runtime SIMD Dispatch (`is_x86_feature_detected!`):** One binary safely runs on every x86-64 CPU—selecting AVX-512VPOPCNTDQ on modern Intel/AMD processors, AVX2 on mainstream desktops/laptops, and portable 64-bit scalar on older hardware with zero risk of `Illegal Instruction` crashes.
- **Rayon Work-Stealing Multithreading:** Parallelizes `Wheel-30 FactorTable`, `Phi_0`, `C2_low`, `C2_high`, `D_tiny`, `C1`, `D_hard`, `P2`, base-prime sieving, and range generation across all CPU cores with compile-time memory safety and zero data races.
- **True $O(x^{1/3}\log^2 x)$ Memory Architecture (`v4.0`):**
  - **Wheel-30 `CompactPiTable`:** 16-byte cache-aligned blocks covering 240 integers each (60x RAM reduction vs. flat `u32` tables), bounded strictly at $z \ll \sqrt{x}$.
  - **Wheel-30 `FactorTable`:** Packed 16-bit coprime-to-30 table (`0.533 * z` bytes — 5.625x Stage-1 RAM reduction).
  - **Division-Free Odd-Only L1d `C2_high`:** Evaluates $u \in (z, \sqrt{x}]$ inside a 12 KB L1d-resident odd bitset presieved for $\{3\dots 29\}$ (`pos = (u - sub_c) >> 1`, zero `/210` in the hot loop).
  - **8-Tier Pre-Filtered `D_hard` & Dual-Interval Bucket-Sieved `P2`:** Eliminates all $O(\sqrt{x})$ arrays.
  - **Pure-Integer Inverse Riemann $R^{-1}(n)$ Estimator:** Zero floating-point arithmetic anywhere in the computational core; unconditionally bracketed via Rosser–Schoenfeld.
- **Interactive Menu, Full CLI & Lossless `.bin` Archives:** Double-click `Prime_Generator.exe` to open the 9-option interactive console menu. Ranges exceeding 100 primes are automatically saved to `.csv`, `.txt`, or lossless `HFPR v1` compressed `.bin` archives (~1.00 byte/prime with 64-bit FNV-1a checksum verification, 100% binary-compatible with the C++20 `v4.0` engine).

---

## Repository Structure

```text
prime_generator/
├── .cargo/config.toml              # Static CRT (+crt-static) for zero-DLL Windows x64 .exe
├── .github/workflows/release.yml   # Automated GitHub Actions CI + Windows x64 .exe builder
├── assets/Prime_Generator.ico      # 8-frame multi-resolution Windows application icon
├── build.rs                        # Embeds icon & Windows VersionInfo metadata (MS_Salimi, 4.0.0)
├── Cargo.toml                      # Crate manifest (rayon + Windows winresource)
├── README.md                       # Project documentation
├── src/
│   ├── lib.rs                      # Library root & cross-platform Peak RSS telemetry
│   ├── math128.rs                  # 128-bit integer roots, ln_fixed, Riemann R^-1, parser
│   ├── wheel.rs                    # Compile-time Wheel-210/30 tables, FlatPhiTable, CompactPiTable
│   ├── simd.rs                     # Runtime AVX-512/AVX2/Scalar dispatch, Presievers, LinearPopcntSieve
│   ├── sieve.rs                    # Parallel Wheel-210 & O(x^(1/3)) streaming local sieves
│   ├── gourdon.rs                  # O(x^(1/3) log^2 x) Gourdon/DR engine & H_Fast(n)
│   ├── archive.rs                  # HFPR v1 compressed .bin writer, verifier & CSV/TXT decoder
│   └── main.rs                     # 9-option interactive menu, full CLI & scaling benchmarks
└── tests/
    └── path8_stress.rs             # Path 8 integration & boundary stress test suite
```

---

## Option 1: Automatic Build on GitHub (No Local Compiler Required)

1. Create a new GitHub repository and upload all extracted files from `H_Fast_Rust_v4_0.zip` (preserving `.cargo/`, `.github/`, `assets/`, `src/`, `tests/`).
2. Open the **Actions** tab in your GitHub repository.
3. The workflow **`Build and Release Prime Generator (Win64 Portable EXE)`** starts automatically on push (or click **Run workflow** manually).
4. Once complete (typically 2–3 minutes), download **`Prime_Generator-v4.0.0-Win64`** from the **Artifacts** section to obtain the ready-to-run `Prime_Generator.exe` and `SHA256SUMS.txt`.
5. To publish a public download under GitHub **Releases**, create a version tag starting with `v` (e.g., `v4.0.0`):
   ```bash
   git tag v4.0.0
   git push origin v4.0.0
   ```

---

## Option 2: Building Locally on 64-Bit Windows (or Linux / macOS)

### Prerequisites
- Install the official Rust toolchain from [https://rustup.rs](https://rustup.rs) (on Windows, choose the default `x86_64-pc-windows-msvc` toolchain with Visual Studio Build Tools).

### Build & Verify Commands
```powershell
# Run the full Path 8 integration stress suite
cargo test --release

# Build the portable zero-DLL executable (with embedded icon & VersionInfo)
cargo build --release

# Launch the interactive menu
.\target\release\Prime_Generator.exe
```

---

## Command-Line Examples

```powershell
# Launch 9-option interactive console menu
.\Prime_Generator.exe

# Display detected runtime SIMD ISA, Rayon threads, and cache sizing
.\Prime_Generator.exe --sys-info

# Run built-in verification suite up to n = 10^12
.\Prime_Generator.exe --test

# Compute exact 10^13-th prime with 9-stage timing & compact table RAM breakdown
.\Prime_Generator.exe 10^13 --breakdown

# Compute exact pi(10^14)
.\Prime_Generator.exe --pi 10^14 --breakdown

# Export 1,000,000 primes to a compressed lossless .bin archive (~1 MB)
.\Prime_Generator.exe 1..1000000 --format bin -o primes_1M.bin --progress

# Verify FNV-1a integrity and decode .bin back to CSV
.\Prime_Generator.exe --decode primes_1M.bin primes_1M.csv

# Run comparative multi-thread scaling benchmark and save CSV report
.\Prime_Generator.exe --bench --bench-scale 12 --bench-threads 1,2,4 --bench-csv bench.csv
```

---

## License & Author

Developed by **MS_Salimi** — Release **v4.0.0** (`2026-12-22`).
