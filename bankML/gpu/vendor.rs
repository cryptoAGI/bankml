// SPDX-License-Identifier: MIT OR Apache-2.0
//! What bankML knows about each GPU vendor's Vulkan stack, and which cards have earned its trust.
//!
//! bankML's GPU path is vendor-neutral by construction: Vulkan opened with `dlopen`, its own SPIR-V, no SDK. What
//! differs between vendors is not the code but the ground it stands on: which drivers expose Vulkan compute, how wide
//! a wave is, whether a driver fuses a multiply and an add, and how a container gets the driver at all. This module
//! holds that knowledge in one place, so `bankml gpu --vendors` can say it and a rented run can check it.
//!
//! **A vendor is supported only when one of its cards has passed `bankml gpu --verify`, with the record in
//! `testing/partial/`.** Everything else here is what to expect, not a claim. The worker does not read this table:
//! a card gets work only after its own `--verify` passes on the machine, whatever its vendor.
//! Details: docs/modules/gpu.md.

use super::Device;

/// One card that passed `bankml gpu --verify`, and where the record is.
#[derive(Debug, Clone, Copy)]
pub struct Verified {
    /// A part of the device name as Vulkan reports it (e.g. "RADV RAVEN2").
    pub card: &'static str,
    pub driver: &'static str,
    /// The first bankML version it passed with.
    pub since: &'static str,
    /// The record, relative to the repository.
    pub record: &'static str,
}

/// What to expect of a vendor's GPUs under Vulkan.
#[derive(Debug, Clone, Copy)]
pub struct Profile {
    /// PCI vendor id.
    pub id: u32,
    pub name: &'static str,
    /// The Vulkan drivers that serve this vendor's cards on Linux.
    pub drivers: &'static [&'static str],
    /// The wave (subgroup) width the kernels meet.
    pub wave: &'static str,
    /// Float behaviour the kernels guard against, and how.
    pub floats: &'static str,
    /// How a container (a rented Hugging Face Job) gets the Vulkan driver.
    pub container: &'static str,
    /// Hugging Face Jobs flavors with this vendor's cards (from `bankml gpu --remote`, 2026-12-18).
    pub hf_flavors: &'static [&'static str],
    pub verified: &'static [Verified],
}

/// Every vendor bankML has a profile for. A card of another vendor is treated the same way: verified on the machine,
/// or not used.
pub const PROFILES: &[Profile] = &[
    Profile {
        id: 0x1002,
        name: "AMD",
        drivers: &["RADV (Mesa, open; the one verified)", "AMDVLK (AMD's open driver, discontinued 2025)", "the proprietary amdgpu-pro Vulkan driver"],
        wave: "64 on GCN and Vega; 32 or 64 on RDNA (the driver chooses for compute)",
        floats: "RADV fuses a multiply and an add into one FMA when it can: the 1-bit inner step and the ternary kernel build \
                 their FMAs exactly (spirv.rs fma_exact); the F16 kernel's products are exact, so fusion cannot change a bit",
        container: "pass /dev/dri (render node) into the container and install Mesa's Vulkan driver (mesa-vulkan-drivers)",
        hf_flavors: &[],
        verified: &[Verified { card: "RADV RAVEN2", driver: "RADV (Mesa)", since: "0.2.13", record: "testing/partial/0.4.94-gpu.txt" }],
    },
    Profile {
        id: 0x10de,
        name: "NVIDIA",
        drivers: &["the proprietary driver (libGLX_nvidia.so.0, ICD nvidia_icd.json)", "NVK (Mesa, open, Turing and newer)"],
        wave: "32 (a warp) on every generation",
        floats: "the compiler contracts a multiply and an add into FFMA: the same guard as RADV applies (fma_exact where a \
                 product is inexact). FP32 denormals are kept by default; the verify data includes them for F16",
        container: "the NVIDIA Container Toolkit mounts the Vulkan driver only when NVIDIA_DRIVER_CAPABILITIES includes \
                    `graphics` (or is `all`); the ICD file may still be missing and is written by hf/jobs/gpu-verify.sh",
        hf_flavors: &["t4-small", "t4-medium", "l4x1", "l4x4", "a10g-small", "a10g-large", "a10g-largex2", "a10g-largex4", "l40sx1", "l40sx4",
                      "l40sx8", "a100-large", "a100x4", "a100x8", "rtx-pro-6000", "h200", "h200x2", "h200x4", "h200x8"],
        verified: &[],
    },
    Profile {
        id: 0x8086,
        name: "Intel",
        drivers: &["ANV (Mesa, open; Gen9 and newer, Arc)"],
        wave: "8, 16 or 32 (the compiler chooses per kernel)",
        floats: "not yet observed by bankML: the verify step finds it on the card",
        container: "pass /dev/dri into the container and install Mesa's Vulkan driver",
        hf_flavors: &[],
        verified: &[],
    },
    Profile {
        id: 0x13b5,
        name: "Arm",
        drivers: &["PanVK (Mesa, open)", "Arm's proprietary Mali driver"],
        wave: "4 to 16 by generation",
        floats: "not yet observed by bankML",
        container: "on the device itself (phones and boards), not rented",
        hf_flavors: &[],
        verified: &[],
    },
    Profile {
        id: 0x5143,
        name: "Qualcomm",
        drivers: &["Turnip (Mesa, open)", "Qualcomm's proprietary Adreno driver"],
        wave: "64 or 128",
        floats: "not yet observed by bankML",
        container: "on the device itself (phones and laptops), not rented",
        hf_flavors: &[],
        verified: &[],
    },
];

/// The profile for a PCI vendor id.
pub fn profile(vendor: u32) -> Option<&'static Profile> {
    PROFILES.iter().find(|p| p.id == vendor)
}

/// The record a device's card matches, if one of its vendor's cards has passed `--verify` before. A match says only
/// that this card's model passed somewhere; the worker still verifies it on this machine.
pub fn verified(d: &Device) -> Option<&'static Verified> {
    profile(d.vendor)?.verified.iter().find(|v| d.name.contains(v.card))
}

/// One line per vendor's standing: verified cards, or what is still owed.
pub fn standing(p: &Profile) -> String {
    if p.verified.is_empty() {
        let rent = if p.hf_flavors.is_empty() { String::new() } else { format!("; rentable on Hugging Face ({} flavors, from {})", p.hf_flavors.len(), p.hf_flavors[0]) };
        format!("{}: not verified — no card has passed `bankml gpu --verify`{rent}", p.name)
    } else {
        let cards: Vec<String> = p.verified.iter().map(|v| format!("{} ({}, since {}; {})", v.card, v.driver, v.since, v.record)).collect();
        format!("{}: verified on {}", p.name, cards.join(", "))
    }
}

/// `bankml gpu --vendors`: every profile, as text.
pub fn report() -> String {
    let mut s = String::from("bankML's GPU vendors (a vendor is supported only when one of its cards passes `bankml gpu --verify`)\n");
    for p in PROFILES {
        s.push_str(&format!("\n{}\n  drivers:   {}\n  wave:      {}\n  floats:    {}\n  container: {}\n",
                            standing(p), p.drivers.join("; "), p.wave, p.floats.split_whitespace().collect::<Vec<_>>().join(" "),
                            p.container.split_whitespace().collect::<Vec<_>>().join(" ")));
        if !p.hf_flavors.is_empty() {
            s.push_str(&format!("  rent:      {} (tools/hf_gpu_job.py; nothing is rented without --yes)\n", p.hf_flavors.join(", ")));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Kind;

    fn dev(vendor: u32, name: &str) -> Device {
        Device { backend: "test", index: 0, name: name.into(), vendor, device: 0, kind: Kind::Discrete, api: "1.3".into(),
                 device_local_bytes: 0, host_visible_device_local: false, compute_queues: 1, sysfs: None, count: 1, usd_per_hour: None }
    }

    /// Only a recorded pass makes a vendor supported (0.4.95): the Vega 3 is, an NVIDIA card is not yet, and every
    /// verified entry points at a record that exists in the repository.
    #[test]
    fn only_a_recorded_pass_makes_a_vendor_supported() {
        assert!(verified(&dev(0x1002, "AMD Radeon Vega 3 Graphics (RADV RAVEN2)")).is_some());
        assert!(verified(&dev(0x1002, "AMD Radeon RX 7900 XTX (RADV NAVI31)")).is_none());
        assert!(verified(&dev(0x10de, "NVIDIA L4")).is_none());
        assert!(standing(profile(0x10de).unwrap()).contains("not verified"));
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for p in PROFILES {
            for v in p.verified {
                assert!(root.join(v.record).is_file(), "{}: {} is missing", p.name, v.record);
            }
        }
        // every vendor id is distinct and named as Device::vendor_name names it
        for p in PROFILES {
            assert_eq!(dev(p.id, "").vendor_name(), p.name);
            assert_eq!(PROFILES.iter().filter(|q| q.id == p.id).count(), 1);
        }
    }

    /// The NVIDIA flavors are the GPU flavors Hugging Face rents: each one parses as a remote NVIDIA device.
    #[test]
    fn the_rentable_flavors_are_nvidia() {
        let p = profile(0x10de).unwrap();
        assert!(p.hf_flavors.contains(&"t4-small") && p.hf_flavors.contains(&"l4x1"));
        assert!(report().contains("NVIDIA: not verified"));
    }
}
