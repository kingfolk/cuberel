//! What this machine offers: memory and devices.
use super::{Device, DeviceChoice, Error, Result};
use crate::datafusion::AdapterOptions;

/// When the memory of the machine is not known.
const UNKNOWN_MEMORY: u64 = 4 << 30;

/// Bytes of memory this process may use.
pub(super) fn memory() -> u64 {
    #[cfg(target_os = "macos")]
    let found = installed();
    #[cfg(target_os = "linux")]
    let found = linux::memory();
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let found = None;
    found.unwrap_or(UNKNOWN_MEMORY)
}

#[cfg(target_os = "macos")]
fn installed() -> Option<u64> {
    let mut bytes = 0_u64;
    let mut size = size_of::<u64>();
    // SAFETY: hw.memsize is a 64-bit integer, and `size` says how much
    // `bytes` holds.
    let failed = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut bytes).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (failed == 0 && bytes > 0).then_some(bytes)
}

#[cfg(any(target_os = "linux", test))]
mod linux {
    #[cfg(target_os = "linux")]
    pub(super) fn memory() -> Option<u64> {
        let read = |path| std::fs::read_to_string(path).ok();
        let installed = total(&read("/proc/meminfo")?)?;
        let limits = [
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ];
        let limit = limits.into_iter().find_map(read);
        Some(
            limit
                .and_then(|l| bytes(&l))
                .map_or(installed, |l| l.min(installed)),
        )
    }

    pub(super) fn total(meminfo: &str) -> Option<u64> {
        let line = meminfo.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
        let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        Some(kib << 10)
    }

    /// A cgroup's limit, unless it is "max".
    pub(super) fn bytes(limit: &str) -> Option<u64> {
        limit.trim().parse().ok().filter(|l| *l > 0)
    }
}

/// Bytes of `4GB`, `512 MiB` or a plain number. Units are powers of 1024.
pub fn parse_size(text: &str) -> Option<u64> {
    let text = text.trim().to_ascii_lowercase();
    let digits = text.find(|c: char| !c.is_ascii_digit() && c != '.');
    let (number, unit) = text.split_at(digits.unwrap_or(text.len()));
    let shift = match unit.trim() {
        "" | "b" => 0,
        "k" | "kb" | "kib" => 10,
        "m" | "mb" | "mib" => 20,
        "g" | "gb" | "gib" => 30,
        "t" | "tb" | "tib" => 40,
        _ => return None,
    };
    let bytes = number.parse::<f64>().ok()? * (1_u64 << shift) as f64;
    (bytes >= 1.0).then_some(bytes as u64)
}

/// The adapter for `choice`, under a memory limit of `limit` bytes.
pub(super) fn open(choice: DeviceChoice, limit: u64) -> Result<(AdapterOptions, Device)> {
    let cpu = |reason: String| {
        let device = Device {
            name: "cpu",
            reason,
        };
        Ok((AdapterOptions::throughput_cpu(), device))
    };
    if choice == DeviceChoice::Cpu {
        return cpu("chosen when the connection was opened".into());
    }
    match metal(limit) {
        Ok((options, reason)) => Ok((
            options,
            Device {
                name: "metal",
                reason,
            },
        )),
        Err(reason) if choice == DeviceChoice::Auto => cpu(reason),
        Err(reason) => Err(Error::user(reason)),
    }
}

#[cfg(not(target_vendor = "apple"))]
fn metal(_: u64) -> std::result::Result<(AdapterOptions, String), String> {
    Err("Metal needs a Mac".into())
}

#[cfg(target_vendor = "apple")]
fn metal(limit: u64) -> std::result::Result<(AdapterOptions, String), String> {
    use crate::{Executor, datafusion::InputCache};
    /// The most device memory for uploaded columns, and their share of the limit.
    const INPUTS: (u64, u64) = (1 << 30, 8);
    // Old or virtual GPUs make the runtime panic instead of reporting it.
    let opened = std::panic::catch_unwind(|| {
        let device = cubecl::Device::metal(Default::default()).map_err(|e| e.to_string())?;
        Executor::new(device.client()).map_err(|e| e.to_string())
    });
    let executor = match opened {
        Ok(Ok(executor)) => executor,
        Ok(Err(e)) => return Err(format!("no usable Metal device: {e}")),
        Err(_) => return Err("no usable Metal device: it failed to start".into()),
    };
    let inputs = InputCache::new(INPUTS.0.min(limit / INPUTS.1));
    Ok((
        AdapterOptions::throughput(executor).with_input_cache(inputs),
        "this machine has a Metal device".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_linux_limits() {
        let meminfo = "MemTotal:       16318480 kB\nMemFree:         1 kB\n";
        assert_eq!(linux::total(meminfo), Some(16318480 << 10));
        assert_eq!(linux::bytes("max\n"), None);
        assert_eq!(linux::bytes("536870912\n"), Some(512 << 20));
    }

    #[test]
    fn sizes() {
        assert_eq!(parse_size("4GB"), Some(4 << 30));
        assert_eq!(parse_size("1.5 MiB"), Some(3 << 19));
        assert_eq!(parse_size("4096"), Some(4096));
        for wrong in ["", "GB", "0", "-1", "4XB", "4 GB GB"] {
            assert_eq!(parse_size(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn this_machine_has_memory() {
        assert!(memory() >= 1 << 28);
    }
}
