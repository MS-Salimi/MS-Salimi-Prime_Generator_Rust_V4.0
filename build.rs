/*
 * =============================================================================
 * Prime Generator (H_Fast v4.0) - Windows Resource Build Script (build.rs)
 * =============================================================================
 *
 * Purpose of Design and Execution:
 *   This Cargo build script runs automatically at compile time on Windows
 *   targets and embeds the multi-resolution application icon
 *   (assets/Prime_Generator.ico) together with official Windows PE VersionInfo
 *   properties (Developer: MS_Salimi, Build Date: 2026-12-22, Version: 4.0.0,
 *   Product Name: Prime Generator) directly into Prime_Generator.exe.
 *
 * Required Inputs:
 *   - assets/Prime_Generator.ico (8-frame 32-bit RGBA Windows icon).
 *   - Cargo target environment variables (CARGO_CFG_TARGET_OS).
 *
 * Produced Outputs:
 *   - Compiled Windows resource object (.res) linked automatically into
 *     Prime_Generator.exe by Cargo. No-op on non-Windows targets.
 * =============================================================================
 */

fn main() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "windows" {
        println!("cargo:rerun-if-changed=assets/Prime_Generator.ico");
        #[cfg(windows)]
        {
            let mut res = winresource::WindowsResource::new();
            res.set_icon("assets/Prime_Generator.ico");
            res.set("ProductName", "Prime Generator");
            res.set(
                "FileDescription",
                "Prime Generator - 128-Bit Pure-Integer H_Fast(n) Engine",
            );
            res.set("CompanyName", "MS_Salimi");
            res.set(
                "LegalCopyright",
                "Copyright (c) 2026 MS_Salimi (Build Date: 2026-12-22)",
            );
            res.set("ProductVersion", "4.0.0 (2026-12-22)");
            res.set("FileVersion", "4.0.0.0");
            res.set("OriginalFilename", "Prime_Generator.exe");
            res.set("InternalName", "Prime_Generator");
            res.set(
                "Comments",
                "Developer: MS_Salimi | Build Date: 2026-12-22 | Version: 4.0.0 | O(x^(1/3) log^2 x) Gourdon/DR with Runtime AVX-512/AVX2 Dispatch & Rayon",
            );
            if let Err(err) = res.compile() {
                eprintln!("Error embedding Windows icon/version resources: {}", err);
                std::process::exit(1);
            }
        }
    }
}
