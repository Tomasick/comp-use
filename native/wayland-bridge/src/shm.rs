//! Tiny `memfd_create` helper shared by `wl_shm` capture buffers and XKB keymaps.

use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::fd::FromRawFd;

pub fn create_memfd(name: &str, size: usize) -> Result<File, String> {
    let cname = CString::new(name).map_err(|_| "invalid memfd name".to_string())?;
    let fd = unsafe { libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(format!("memfd_create failed: {}", std::io::Error::last_os_error()));
    }
    let file = unsafe { File::from_raw_fd(fd) };
    file.set_len(size as u64)
        .map_err(|e| format!("memfd set_len({size}) failed: {e}"))?;
    Ok(file)
}

pub fn create_memfd_with_bytes(name: &str, data: &[u8]) -> Result<File, String> {
    let mut file = create_memfd(name, data.len())?;
    file.write_all(data)
        .map_err(|e| format!("memfd write failed: {e}"))?;
    Ok(file)
}
