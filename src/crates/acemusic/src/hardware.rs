//! What this computer has, found without Python: before the environment is installed, the
//! command line, the service and the desktop launcher all need the same answer.
use serde::Serialize;
use std::path::Path;
use std::process::{Command, Stdio};

const GIB: u64 = 1 << 30;

/// The generation of an NVIDIA GPU, as far as its name tells. It decides which quantized
/// language-model formats the GPU can run; the installed runtime confirms it later.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    /// RTX 50 series.
    Blackwell,
    /// RTX 40 series.
    Ada,
    /// RTX 30 series.
    Ampere,
    /// RTX 20 and GTX 16 series.
    Turing,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Gpu {
    pub index: u32,
    pub vendor: &'static str,
    pub name: String,
    pub family: Family,
    pub total_bytes: u64,
    pub free_bytes: Option<u64>,
    /// CUDA and nvidia-smi can enumerate the same devices in different orders.
    /// Keep the physical identifier local to the launcher.
    #[serde(skip)]
    pub cuda_uuid: Option<String>,
    pub driver: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Hardware {
    pub os: &'static str,
    pub arch: &'static str,
    /// Installed system memory; on Apple silicon the GPU shares it.
    pub ram_bytes: Option<u64>,
    pub unified_memory: bool,
    pub gpus: Vec<Gpu>,
    /// Set when ACEMUSIC_SIMULATE_VRAM_GIB replaced the detected GPU memory.
    pub simulated: bool,
}

impl Hardware {
    /// Position of the GPU the models run on: the first one whose vendor has a plan, and the
    /// first of all when none has one. Windows lists an integrated and a discrete adapter in
    /// registry order, which is not an order of preference.
    pub fn primary(&self) -> Option<usize> {
        let known = |gpu: &Gpu| matches!(gpu.vendor, "nvidia" | "apple" | "amd" | "musa");
        self.gpus
            .iter()
            .position(known)
            .or(if self.gpus.is_empty() { None } else { Some(0) })
    }

    /// The GPU the models run on, as the workers use device 0.
    pub fn gpu(&self) -> Option<&Gpu> {
        self.primary().map(|index| &self.gpus[index])
    }

    /// The Moore Threads card, when one is installed. Its environment is prepared by hand,
    /// so `acemusic hardware` and `acemusic setup` name the manual steps instead of a plan.
    pub fn musa(&self) -> Option<&Gpu> {
        self.gpus.iter().find(|gpu| gpu.vendor == "musa")
    }
}

/// Read the generation out of a product name such as "NVIDIA GeForce RTX 4070 Laptop GPU".
pub fn family(name: &str) -> Family {
    let upper = name.to_ascii_uppercase();
    let number = |prefix: &str| -> Option<u32> {
        let rest = &upper[upper.find(prefix)? + prefix.len()..];
        let digits: String = rest
            .trim_start()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        digits.parse().ok()
    };
    if let Some(model) = number("RTX") {
        return match model {
            5000..=5999 => Family::Blackwell,
            4000..=4999 => Family::Ada,
            3000..=3999 => Family::Ampere,
            2000..=2999 => Family::Turing,
            _ => Family::Unknown,
        };
    }
    match number("GTX") {
        Some(1600..=1699) => Family::Turing,
        _ => Family::Unknown,
    }
}

/// Rows of `nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,uuid
/// --format=csv,noheader,nounits`; memory is in MiB. Rows that do not parse are skipped.
pub fn parse_nvidia_smi(output: &str) -> Vec<Gpu> {
    output
        .lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let [index, name, total, free, driver, rest @ ..] = fields.as_slice() else {
                return None;
            };
            // Missing or unsupported UUIDs must not hide the card from the planner.
            let cuda_uuid = match rest {
                [value] => value
                    .strip_prefix("GPU-")
                    .and_then(|id| uuid::Uuid::try_parse(id).ok())
                    .map(|id| format!("GPU-{id}")),
                [] => None,
                _ => return None,
            };
            let mib = |text: &str| text.parse::<u64>().ok().map(|value| value << 20);
            Some(Gpu {
                index: index.parse().ok()?,
                vendor: "nvidia",
                name: (*name).to_string(),
                family: family(name),
                total_bytes: mib(total)?,
                free_bytes: mib(free),
                cuda_uuid,
                driver: Some((*driver).to_string()).filter(|text| !text.is_empty()),
            })
        })
        .collect()
}

/// Keep the planning card first for the CLI, service and desktop. Its index
/// remains the physical nvidia-smi index, not the position in this list.
fn order_nvidia(gpus: &mut Vec<Gpu>, visible: Option<&str>) {
    let selected = match visible {
        Some(mask) => {
            // Both workers use CUDA logical device zero. Never skip a bad first
            // selector and plan for a later (possibly invisible) card.
            let first = mask.split(',').next().unwrap_or_default().trim();
            // A physical-card query cannot resolve a MIG instance, or a UUID
            // on legacy drivers. Leave those setups as they were.
            if first.starts_with("MIG-")
                || (first.starts_with("GPU-") && gpus.iter().any(|gpu| gpu.cuda_uuid.is_none()))
            {
                return;
            }
            let index = first.parse::<u32>().ok();
            let mut matches = gpus.iter().enumerate().filter(|(_, gpu)| {
                Some(gpu.index) == index
                    || (first.starts_with("GPU-")
                        && first.len() > 4
                        && gpu
                            .cuda_uuid
                            .as_ref()
                            .is_some_and(|id| id.starts_with(first)))
            });
            let Some((position, _)) = matches.next() else {
                gpus.clear();
                return;
            };
            if matches.next().is_some() {
                gpus.clear();
                return;
            }
            position
        }
        // The launcher can only pin a different card reliably by UUID.
        // Keep the original ordering on ties and on older drivers.
        None if gpus.iter().all(|gpu| gpu.cuda_uuid.is_some()) => gpus
            .iter()
            .enumerate()
            .min_by_key(|(_, gpu)| std::cmp::Reverse(gpu.total_bytes))
            .map_or(0, |(position, _)| position),
        None => return,
    };
    if selected != 0 {
        gpus[..=selected].rotate_right(1);
    }
}

fn run(program: &str, arguments: &[&str]) -> Option<String> {
    let mut command = Command::new(program);
    crate::runtime::quiet_console(&mut command);
    let output = command
        .args(arguments)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The vendor a Windows device id names: ``PCI\VEN_1002&...`` is AMD, ``VEN_10DE`` NVIDIA.
pub fn vendor_of(device_id: &str) -> &'static str {
    let upper = device_id.to_ascii_uppercase();
    if upper.contains("VEN_1002") {
        "amd"
    } else if upper.contains("VEN_10DE") {
        "nvidia"
    } else if upper.contains("VEN_8086") {
        "intel"
    } else {
        "unknown"
    }
}

/// Rows of the display-adapter registry over real VRAM, as ``(device id, description, bytes)``.
///
/// Windows reports the AMD card's memory only here: ``AdapterRAM`` from WMI is a 32-bit field
/// that stops at 4 GiB, while the driver publishes the real size per adapter. Virtual display
/// adapters belong to a different class key and never appear.
#[cfg(windows)]
pub fn parse_display_adapters(rows: &[(String, String, Option<u64>)]) -> Vec<Gpu> {
    let mut seen = std::collections::HashSet::new();
    rows.iter()
        .filter(|(_, _, memory)| memory.is_some())
        .filter(|(id, name, _)| seen.insert((id.clone(), name.clone())))
        .enumerate()
        .map(|(index, (id, name, memory))| Gpu {
            index: index as u32,
            vendor: vendor_of(id),
            name: name.clone(),
            family: family(name),
            total_bytes: memory.unwrap_or(0),
            free_bytes: None,
            cuda_uuid: None,
            driver: None,
        })
        .collect()
}

/// The AMD card (or cards) the kernel's DRM tree lists under `drm`.
///
/// Linux has no `nvidia-smi` for a Radeon, and the ROCm tools are installed only together
/// with ROCm, so setup and the plan read the driver's own answers instead: every
/// `/sys/class/drm/cardN/device` whose vendor id is `0x1002` is an AMD GPU, with its VRAM
/// sizes and product name beside it. `acemusic/profile/device.py` reads the same
/// files, so the benchmark and the command line describe one machine the same way.
///
/// A card without a readable VRAM size (an integrated GPU, or a kernel that predates the
/// attribute) still counts as found, with no memory reported.
pub fn amd_gpus_in(drm: &Path) -> Vec<Gpu> {
    drm_gpus_in(drm, "0x1002")
}

/// The Moore Threads cards the kernel's DRM tree lists under `drm`.
///
/// The MUSA driver publishes its cards beside the AMD ones, under vendor id
/// `0x1ed5`. It does not write `mem_info_vram_total`; each card's own `gpu-info`
/// file carries `VRAM total size:0x1400000000` instead. The published attributes
/// are only the vendor and device ids, so a known device id gets its product name
/// and everything else is described as a Moore Threads GPU.
pub fn musa_gpus_in(drm: &Path) -> Vec<Gpu> {
    drm_gpus_in(drm, MUSA_VENDOR_ID)
}

/// The vendor id the MUSA driver reports for a Moore Threads card.
const MUSA_VENDOR_ID: &str = "0x1ed5";

/// A Moore Threads product name from its PCI device id, as `mthreads-gmi` prints
/// it. Unknown ids keep the name the rest of the tooling uses.
fn musa_name(device_id: &str) -> String {
    match device_id.trim().to_ascii_lowercase().as_str() {
        "0x0400" => "MTT S5000".into(),
        _ => "Moore Threads GPU".into(),
    }
}

/// The VRAM size a MUSA card publishes as `VRAM total size:0x...`.
fn musa_vram(text: &str) -> Option<u64> {
    let value = text.rsplit_once(':').map(|(_, value)| value.trim())?;
    u64::from_str_radix(value.trim_start_matches("0x"), 16).ok()
}

/// The cards of one vendor the kernel's DRM tree lists. Each driver publishes
/// the attributes it has, so the shared scan only decides which ones to read; a
/// card whose memory cannot be read is still reported, with zero bytes.
fn drm_gpus_in(drm: &Path, vendor_id: &str) -> Vec<Gpu> {
    let Ok(entries) = std::fs::read_dir(drm) else {
        return Vec::new();
    };
    let mut cards: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    cards.sort();
    let musa = vendor_id == MUSA_VENDOR_ID;
    let mut gpus: Vec<Gpu> = Vec::new();
    for card in cards {
        // `card0` is a GPU; `card0-DP-1` is one of its connectors and shares the prefix.
        let Some(name) = card.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let digits = name.strip_prefix("card").unwrap_or_default();
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        let device = card.join("device");
        let vendor = std::fs::read_to_string(device.join("vendor")).unwrap_or_default();
        // The driver writes the id in hexadecimal, `0x1002` for AMD and `0x1ed5` for MUSA.
        if !vendor.trim().eq_ignore_ascii_case(vendor_id) {
            continue;
        }
        let read = |file: &str| std::fs::read_to_string(device.join(file)).ok();
        let number = |file: &str| read(file).and_then(|text| text.trim().parse::<u64>().ok());
        // MUSA publishes the size in `gpu-info`; an AMD card in `mem_info_vram_total`.
        let total_bytes = if musa {
            read("gpu-info")
                .and_then(|text| musa_vram(&text))
                .or_else(|| number("mem_info_vram_total"))
                .unwrap_or(0)
        } else {
            number("mem_info_vram_total").unwrap_or(0)
        };
        // Only the AMD driver publishes current usage; MUSA reports it per process instead.
        let used = if musa {
            None
        } else {
            number("mem_info_vram_used")
        };
        let device_id = read("device").unwrap_or_default();
        gpus.push(Gpu {
            index: gpus.len() as u32,
            vendor: if musa { "musa" } else { "amd" },
            name: read("product_name")
                .map(|text| text.trim().to_string())
                .filter(|text| !text.is_empty())
                .unwrap_or_else(|| {
                    if musa {
                        musa_name(&device_id)
                    } else {
                        "AMD GPU".into()
                    }
                }),
            family: Family::Unknown,
            total_bytes,
            // Only meaningful when both files answered; the driver reports reserved VRAM too.
            free_bytes: used
                .filter(|_| total_bytes > 0)
                .map(|used| total_bytes.saturating_sub(used)),
            cuda_uuid: None,
            driver: read("driver/module/version")
                .map(|text| text.trim().to_string())
                .filter(|text| !text.is_empty()),
        });
    }
    gpus
}

/// Read the display-class key: one subkey per installed GPU driver.
#[cfg(windows)]
fn windows_adapters() -> Vec<Gpu> {
    use windows_sys::Win32::Foundation::{ERROR_NO_MORE_ITEMS, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{
        HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_QWORD, REG_SZ, RegCloseKey, RegEnumKeyExW,
        RegOpenKeyExW, RegQueryValueExW,
    };

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    struct Key(HKEY);

    impl Key {
        fn open(path: &str) -> Option<Self> {
            let path = wide(path);
            let mut handle: HKEY = std::ptr::null_mut();
            let status = unsafe {
                RegOpenKeyExW(HKEY_LOCAL_MACHINE, path.as_ptr(), 0, KEY_READ, &mut handle)
            };
            (status == ERROR_SUCCESS).then_some(Self(handle))
        }

        fn raw(&self, name: &str) -> Option<(u32, Vec<u8>)> {
            let name = wide(name);
            let mut kind = 0u32;
            let mut size = 0u32;
            let status = unsafe {
                RegQueryValueExW(
                    self.0,
                    name.as_ptr(),
                    std::ptr::null(),
                    &mut kind,
                    std::ptr::null_mut(),
                    &mut size,
                )
            };
            if status != ERROR_SUCCESS || size == 0 {
                return None;
            }
            let mut data = vec![0u8; size as usize];
            let mut written = size;
            let status = unsafe {
                RegQueryValueExW(
                    self.0,
                    name.as_ptr(),
                    std::ptr::null(),
                    &mut kind,
                    data.as_mut_ptr(),
                    &mut written,
                )
            };
            if status != ERROR_SUCCESS {
                return None;
            }
            data.truncate(written as usize);
            Some((kind, data))
        }

        fn text(&self, name: &str) -> Option<String> {
            let (kind, data) = self.raw(name)?;
            if kind != REG_SZ {
                return None;
            }
            let units: Vec<u16> = data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            let end = units
                .iter()
                .position(|&unit| unit == 0)
                .unwrap_or(units.len());
            Some(String::from_utf16_lossy(&units[..end]))
        }

        fn qword(&self, name: &str) -> Option<u64> {
            let (kind, data) = self.raw(name)?;
            if kind != REG_QWORD || data.len() < 8 {
                return None;
            }
            Some(u64::from_le_bytes(data[..8].try_into().ok()?))
        }

        fn subkeys(&self) -> Vec<String> {
            let mut names = Vec::new();
            for index in 0u32.. {
                let mut buffer = [0u16; 128];
                let mut length = buffer.len() as u32;
                let status = unsafe {
                    RegEnumKeyExW(
                        self.0,
                        index,
                        buffer.as_mut_ptr(),
                        &mut length,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                    )
                };
                if status == ERROR_NO_MORE_ITEMS {
                    break;
                }
                if status != ERROR_SUCCESS {
                    break;
                }
                names.push(String::from_utf16_lossy(&buffer[..length as usize]));
            }
            names
        }
    }

    impl Drop for Key {
        fn drop(&mut self) {
            unsafe { RegCloseKey(self.0) };
        }
    }

    let Some(class) =
        Key::open(r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}")
    else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for name in class.subkeys() {
        let Some(key) = Key::open(&format!(
            r"SYSTEM\CurrentControlSet\Control\Class\{{4d36e968-e325-11ce-bfc1-08002be10318}}\{name}"
        )) else {
            continue;
        };
        let Some(description) = key.text("DriverDesc") else {
            continue;
        };
        let id = key.text("MatchingDeviceId").unwrap_or_default();
        rows.push((
            id,
            description,
            key.qword("HardwareInformation.qwMemorySize"),
        ));
    }
    parse_display_adapters(&rows)
}

#[cfg(windows)]
fn ram_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys)
}

#[cfg(target_os = "linux")]
fn ram_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib << 10)
}

#[cfg(target_os = "macos")]
fn ram_bytes() -> Option<u64> {
    run("sysctl", &["-n", "hw.memsize"])?.trim().parse().ok()
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn ram_bytes() -> Option<u64> {
    None
}

/// Detect the computer. Never fails: what cannot be found is absent.
pub fn detect() -> Hardware {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let ram = ram_bytes();
    let unified = os == "macos" && arch == "aarch64";
    let mut gpus = if unified {
        // The GPU allocates from system memory; how much it may take is the plan's concern.
        vec![Gpu {
            index: 0,
            vendor: "apple",
            name: run("sysctl", &["-n", "machdep.cpu.brand_string"])
                .map(|text| text.trim().to_string())
                .unwrap_or_else(|| "Apple silicon".into()),
            family: Family::Unknown,
            total_bytes: ram.unwrap_or(0),
            free_bytes: None,
            cuda_uuid: None,
            driver: None,
        }]
    } else {
        // Older drivers may reject the UUID query. Keep their original plan
        // and let CUDA use its default device ordering in that case.
        let query = |fields: &str| run("nvidia-smi", &[fields, "--format=csv,noheader,nounits"]);
        let mut nvidia =
            query("--query-gpu=index,name,memory.total,memory.free,driver_version,uuid")
                .or_else(|| query("--query-gpu=index,name,memory.total,memory.free,driver_version"))
                .map(|text| parse_nvidia_smi(&text))
                .unwrap_or_default();
        if nvidia.is_empty() {
            // No NVIDIA GPU answered. Windows lists its adapters in the registry and Linux
            // publishes a Radeon in the DRM tree, which is also where the benchmark reads
            // it; either way this is how an AMD card on ROCm is found.
            #[cfg(windows)]
            {
                windows_adapters()
            }
            #[cfg(target_os = "linux")]
            {
                // AMD cards come first, so a machine with both keeps the order it had.
                let drm = Path::new("/sys/class/drm");
                let mut found = amd_gpus_in(drm);
                found.extend(musa_gpus_in(drm));
                for (index, gpu) in found.iter_mut().enumerate() {
                    gpu.index = index as u32;
                }
                found
            }
            #[cfg(not(any(windows, target_os = "linux")))]
            {
                Vec::new()
            }
        } else {
            order_nvidia(
                &mut nvidia,
                std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(),
            );
            nvidia
        }
    };
    // For trying the plan of a smaller GPU on a larger one. It changes what is reported and
    // recommended; it does not limit what the models may allocate.
    let simulated = std::env::var("ACEMUSIC_SIMULATE_VRAM_GIB")
        .ok()
        .and_then(|text| text.parse::<f64>().ok())
        .filter(|gib| gib.is_finite() && *gib > 0.0)
        .zip(
            gpus.iter()
                .position(|gpu| matches!(gpu.vendor, "nvidia" | "apple" | "amd" | "musa"))
                .or(if gpus.is_empty() { None } else { Some(0) })
                .map(|index| &mut gpus[index]),
        )
        .map(|(gib, gpu)| {
            gpu.total_bytes = (gib * GIB as f64) as u64;
            gpu.free_bytes = None;
        })
        .is_some();
    Hardware {
        os,
        arch,
        ram_bytes: ram,
        unified_memory: unified,
        gpus,
        simulated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_names_give_the_generation() {
        for (name, expected) in [
            ("NVIDIA GeForce RTX 5060 Laptop GPU", Family::Blackwell),
            ("NVIDIA GeForce RTX 4090", Family::Ada),
            ("NVIDIA GeForce RTX 3080", Family::Ampere),
            ("GeForce RTX 2070 SUPER", Family::Turing),
            ("NVIDIA GeForce GTX 1660 Ti", Family::Turing),
            ("NVIDIA GeForce GTX 1080 Ti", Family::Unknown),
            ("NVIDIA RTX A6000", Family::Unknown),
            ("Tesla T4", Family::Unknown),
        ] {
            assert_eq!(family(name), expected, "{name}");
        }
    }

    #[test]
    fn nvidia_smi_rows_become_gpus() {
        let gpus = parse_nvidia_smi(
            "0, NVIDIA GeForce RTX 3080, 10240, 8756, 591.86\n1, NVIDIA GeForce RTX 4090, 24564, 24000, 591.86\n",
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].total_bytes, 10240 << 20);
        assert_eq!(gpus[0].free_bytes, Some(8756 << 20));
        assert_eq!(gpus[0].family, Family::Ampere);
        assert_eq!(gpus[0].driver.as_deref(), Some("591.86"));
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].family, Family::Ada);
    }

    #[test]
    fn planning_card_uses_capacity_unless_cuda_selects_another() {
        let cards = parse_nvidia_smi(
            "0, RTX 3070 Laptop GPU, 8192, 5800, 610.47, GPU-abc01234-abcd-4321-abcd-000000000001\n\
             1, RTX 5060 Ti, 16282, 4100, 610.47, GPU-abc15678-abcd-4321-abcd-000000000002",
        );
        let plan = |mask| {
            let mut gpus = cards.clone();
            order_nvidia(&mut gpus, mask);
            Hardware {
                os: "windows",
                arch: "x86_64",
                ram_bytes: None,
                unified_memory: false,
                gpus,
                simulated: false,
            }
        };
        for mask in [
            None,
            Some("1,0"),
            Some("GPU-abc1"),
            cards[1].cuda_uuid.as_deref(),
        ] {
            let hardware = plan(mask);
            assert_eq!(hardware.gpu(), Some(&cards[1]));
            assert_eq!(hardware.gpus[1], cards[0]);
            assert!(!crate::plan::recommend(&hardware).unwrap().low_vram);
        }
        let smaller = plan(Some("0,1"));
        assert_eq!(smaller.gpu(), Some(&cards[0]));
        assert!(crate::plan::recommend(&smaller).unwrap().low_vram);
        for mask in ["", "-1", "3,1", "GPU-abc", "GPU-not-found"] {
            assert!(crate::plan::recommend(&plan(Some(mask))).is_none());
        }
        let mut legacy = cards.clone();
        legacy[0].cuda_uuid = None;
        order_nvidia(&mut legacy, None);
        assert_eq!(legacy[0].index, 0);
        order_nvidia(&mut legacy, Some("GPU-abc0"));
        assert_eq!(legacy[0].index, 0);
        assert_eq!(plan(Some("MIG-abc0")).gpus, cards);
        let mut tied = cards;
        tied[0].total_bytes = tied[1].total_bytes;
        order_nvidia(&mut tied, None);
        assert_eq!(tied[0].index, 0);
    }

    #[test]
    fn unreadable_rows_are_skipped() {
        assert!(parse_nvidia_smi("NVIDIA-SMI has failed\n").is_empty());
        assert!(parse_nvidia_smi("0, Some GPU, [N/A], [N/A], 1.0\n").is_empty());
        // Free memory may be unavailable while the total is known.
        let gpus = parse_nvidia_smi("0, NVIDIA GeForce RTX 3080, 10240, [N/A], 591.86\n");
        assert_eq!(gpus[0].free_bytes, None);
        assert_eq!(gpus[0].cuda_uuid, None);
        let gpus = parse_nvidia_smi("0, RTX 3080, 10240, 9000, 591.86, [N/A]\n");
        assert_eq!(gpus[0].cuda_uuid, None);
    }

    #[test]
    fn device_ids_name_the_vendor() {
        let amd = r"PCI\VEN_1002&DEV_7590&SUBSYS_2437148C&REV_C0\8&2CDB2F8E&0&000000080039";
        let nvidia = r"PCI\VEN_10DE&DEV_2684&SUBSYS_88881043&REV_A1\4&1A0D1B2E&0&0008";
        let intel = r"PCI\VEN_8086&DEV_7D51&SUBSYS_11241043&REV_03\3&11583659&0&10";
        assert_eq!(vendor_of(amd), "amd");
        assert_eq!(vendor_of(nvidia), "nvidia");
        assert_eq!(vendor_of(intel), "intel");
        assert_eq!(vendor_of(""), "unknown");
    }

    #[cfg(windows)]
    #[test]
    fn registry_adapters_keep_real_memory_and_skip_duplicates() {
        let amd = r"PCI\VEN_1002&DEV_7590&SUBSYS_2437148C&REV_C0\8&2CDB2F8E&0&000000080039";
        let rows = vec![
            (
                amd.to_string(),
                "AMD Radeon RX 9060 XT".to_string(),
                Some(16_304 << 20),
            ),
            // The driver publishes the same card under a second subkey.
            (
                amd.to_string(),
                "AMD Radeon RX 9060 XT".to_string(),
                Some(16_304 << 20),
            ),
            // An adapter whose memory the driver does not publish is not a GPU to plan for.
            (
                "ROOT\\DISPLAY\\0000".to_string(),
                "Virtual Display Adapter".to_string(),
                None,
            ),
        ];
        let gpus = parse_display_adapters(&rows);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, "amd");
        assert_eq!(gpus[0].total_bytes, 16_304 << 20);
        assert_eq!(gpus[0].free_bytes, None);
    }

    /// A DRM tree of this shape is what the amdgpu driver publishes; writing it to a
    /// temporary directory keeps the parser testable where no AMD card exists.
    fn drm_tree(cards: &[(&str, &[(&str, &str)])]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("acemusic-drm-{}", uuid::Uuid::new_v4()));
        for (name, files) in cards {
            let device = root.join(name).join("device");
            std::fs::create_dir_all(&device).unwrap();
            for (file, text) in *files {
                let path = device.join(file);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, text).unwrap();
            }
        }
        root
    }

    #[test]
    fn sysfs_describes_the_amd_cards() {
        let root = drm_tree(&[
            (
                "card0",
                &[
                    ("vendor", "0x1002\n"),
                    ("mem_info_vram_total", "17163091968\n"),
                    ("mem_info_vram_used", "1073741824\n"),
                    ("product_name", "AMD Radeon RX 9060 XT\n"),
                    ("driver/module/version", "6.16.3\n"),
                ],
            ),
            // An Intel card in the same tree is not an AMD GPU.
            (
                "card1",
                &[("vendor", "0x8086\n"), ("product_name", "Intel Arc\n")],
            ),
            // An integrated GPU publishes a vendor but no VRAM size; it still counts.
            ("card2", &[("vendor", "0x1002\n")]),
            // A connector repeats the card's name and must not become a second GPU.
            ("card0-DP-1", &[("vendor", "0x1002\n")]),
        ]);
        let gpus = amd_gpus_in(&root);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(gpus.len(), 2, "{gpus:?}");
        assert_eq!(gpus[0].vendor, "amd");
        assert_eq!(gpus[0].name, "AMD Radeon RX 9060 XT");
        assert_eq!(gpus[0].total_bytes, 17_163_091_968);
        assert_eq!(gpus[0].free_bytes, Some(17_163_091_968 - 1_073_741_824));
        assert_eq!(gpus[0].driver.as_deref(), Some("6.16.3"));
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].name, "AMD GPU");
        assert_eq!(gpus[1].total_bytes, 0);
        assert_eq!(gpus[1].free_bytes, None);
    }

    #[test]
    fn a_tree_without_an_amd_card_is_empty() {
        let root = drm_tree(&[("card0", &[("vendor", "0x10de\n")])]);
        assert!(amd_gpus_in(&root).is_empty());
        assert!(amd_gpus_in(&root.join("missing")).is_empty());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn sysfs_describes_the_moore_threads_cards() {
        // The MUSA driver publishes the vendor and device ids, the size in `gpu-info`, and no
        // current usage. A card whose size is missing still counts as found.
        let root = drm_tree(&[
            (
                "card0",
                &[
                    ("vendor", "0x1ed5\n"),
                    ("device", "0x0400\n"),
                    ("gpu-info", "VRAM total size:0x1400000000\n"),
                ],
            ),
            ("card1", &[("vendor", "0x1ed5\n"), ("device", "0x0999\n")]),
            // The AMD and NVIDIA ids beside it are not Moore Threads cards.
            ("card2", &[("vendor", "0x1002\n")]),
            ("card3", &[("vendor", "0x10de\n")]),
            // A connector repeats the card's name and must not become a second GPU.
            ("card0-DP-1", &[("vendor", "0x1ed5\n")]),
        ]);
        let gpus = musa_gpus_in(&root);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(gpus.len(), 2, "{gpus:?}");
        assert_eq!(gpus[0].vendor, "musa");
        assert_eq!(gpus[0].name, "MTT S5000");
        assert_eq!(gpus[0].total_bytes, 0x0014_0000_0000);
        assert_eq!(gpus[0].free_bytes, None);
        assert_eq!(gpus[0].index, 0);
        // An unknown device id keeps the generic name, and a card without `gpu-info` has no
        // memory reported.
        assert_eq!(gpus[1].name, "Moore Threads GPU");
        assert_eq!(gpus[1].total_bytes, 0);
        assert_eq!(gpus[1].index, 1);
    }

    #[test]
    fn the_discrete_adapter_is_the_primary_one() {
        let gpu = |vendor: &'static str, name: &str| Gpu {
            index: 0,
            vendor,
            name: name.into(),
            family: Family::Unknown,
            total_bytes: 1 << 30,
            free_bytes: None,
            cuda_uuid: None,
            driver: None,
        };
        let hardware = Hardware {
            os: "windows",
            arch: "x86_64",
            ram_bytes: None,
            unified_memory: false,
            // Windows lists the integrated adapter first on a laptop.
            gpus: vec![
                gpu("intel", "Intel Arc 140T"),
                gpu("amd", "AMD Radeon RX 9060 XT"),
            ],
            simulated: false,
        };
        assert_eq!(hardware.primary(), Some(1));
        assert_eq!(hardware.gpu().map(|gpu| gpu.vendor), Some("amd"));
    }

    #[test]
    fn a_moore_threads_card_is_found_but_has_no_plan() {
        let gpu = Gpu {
            index: 0,
            vendor: "musa",
            name: "MTT S5000".into(),
            family: Family::Unknown,
            total_bytes: 80 << 30,
            free_bytes: None,
            cuda_uuid: None,
            driver: None,
        };
        let hardware = Hardware {
            os: "linux",
            arch: "x86_64",
            ram_bytes: None,
            unified_memory: false,
            gpus: vec![gpu],
            simulated: false,
        };
        // It is a card the workers can use, so it is the primary one...
        assert_eq!(hardware.primary(), Some(0));
        assert_eq!(
            hardware.musa().map(|gpu| gpu.name.as_str()),
            Some("MTT S5000")
        );
        // ...but its environment is prepared by hand, so no row is recommended for it.
        assert!(crate::plan::recommend(&hardware).is_none());
    }
}
