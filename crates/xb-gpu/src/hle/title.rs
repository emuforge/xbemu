//! XBE header parsing and title metadata extraction over guest virtual memory.
//!
//! Reads and validates the loaded XBE image header at `0x0001_0000`, decodes
//! retail/debug/plain entry points and kernel thunk tables, extracts section
//! and library tables, and identifies Direct3D / XGRPH library ranges.

use std::fmt;

/// Magic word `"XBEH"` (`0x48454258`) at offset `0x000` of every XBE header.
pub const XBE_MAGIC: u32 = 0x4845_4258;

/// Guest virtual address where the Xbox kernel maps the XBE header.
pub const XBE_HDR_VA: u32 = 0x0001_0000;

/// Maximum header byte length copied from guest memory.
pub const XBE_HDR_MAX: u32 = 0x8000;

/// Minimum byte length of the fixed XBE header block.
pub const XBE_MIN_HDR_LEN: u32 = 0x178;

/// Maximum accepted XBE image size (64 MiB).
pub const XBE_MAX_IMAGE: u32 = 64 << 20;

/// XOR key for retail entry point addresses.
pub const XBE_ENTRY_KEY_RETAIL: u32 = 0xA8FC_57AB;

/// XOR key for debug entry point addresses.
pub const XBE_ENTRY_KEY_DEBUG: u32 = 0x9485_9D4B;

/// XOR key for retail kernel thunk table addresses.
pub const XBE_THUNK_KEY_RETAIL: u32 = 0x5B6D_40B6;

/// XOR key for debug kernel thunk table addresses.
pub const XBE_THUNK_KEY_DEBUG: u32 = 0xEFB1_F152;

/// Section flag: writable.
pub const XBE_SEC_WRITABLE: u32 = 0x01;

/// Section flag: preloaded at boot.
pub const XBE_SEC_PRELOAD: u32 = 0x02;

/// Section flag: executable code.
pub const XBE_SEC_EXECUTABLE: u32 = 0x04;

/// Maximum number of section headers accepted by [`XbeInfo::parse`].
pub const XBE_MAX_SECTIONS: usize = 512;

/// Maximum number of library version entries accepted by [`XbeInfo::parse`].
pub const XBE_MAX_LIBS: usize = 48;

/// Maximum number of D3D/XGRPH library VA ranges tracked on [`XbeInfo`].
pub const XBE_MAX_LIB_RANGES: usize = 8;

const XO_MAGIC: usize = 0x000;
const XO_BASE: usize = 0x104;
const XO_SIZEOF_HEADERS: usize = 0x108;
const XO_SIZEOF_IMAGE: usize = 0x10C;
const XO_TIMEDATE: usize = 0x114;
const XO_CERT_ADDR: usize = 0x118;
const XO_NSECTIONS: usize = 0x11C;
const XO_SECTIONS_ADDR: usize = 0x120;
const XO_ENTRY: usize = 0x128;
const XO_KERNEL_THUNK: usize = 0x158;
const XO_NLIBS: usize = 0x160;
const XO_LIBS_ADDR: usize = 0x164;

const SEC_HDR_SIZE: usize = 56;
const LIB_SIZE: usize = 16;
const CERT_TITLE_ID: usize = 0x08;

/// Why an XBE header could not be read or parsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XbeError {
    /// Header buffer is shorter than the fixed header (`0x178` bytes) or guest
    /// virtual memory could not be read.
    Short,
    /// Header does not start with [`XBE_MAGIC`].
    Magic,
    /// Section or library table exceeds the header bounds or limits, or the
    /// image exceeds [`XBE_MAX_IMAGE`].
    Range,
    /// Entry point does not fall within `[base, base + sizeof_image)` under
    /// retail, debug, or unencoded keys.
    Entry,
}

impl fmt::Display for XbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Short => f.write_str("XBE header is truncated or unreadable"),
            Self::Magic => f.write_str("XBE magic mismatch"),
            Self::Range => f.write_str("XBE section or library table out of range"),
            Self::Entry => f.write_str("XBE entry point outside image bounds"),
        }
    }
}

impl std::error::Error for XbeError {}

/// One section entry from an XBE header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XbeSection {
    /// Section name (up to 8 ASCII bytes).
    pub name: String,
    /// Section flags (`XBE_SEC_*`).
    pub flags: u32,
    /// Virtual load address.
    pub va: u32,
    /// Virtual size in bytes.
    pub vsize: u32,
    /// File offset of raw section bytes.
    pub raw_off: u32,
    /// Raw section byte size.
    pub raw_size: u32,
}

/// One SDK library version entry from an XBE header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XbeLib {
    /// Library name (up to 8 ASCII bytes, e.g. `"D3D8"` or `"D3D8LTCG"`).
    pub name: String,
    /// Major version number.
    pub major: u16,
    /// Minor version number.
    pub minor: u16,
    /// XDK build number.
    pub build: u16,
    /// Quick-fix engineering patch number.
    pub qfe: u16,
    /// `true` when compiled as a debug library build.
    pub debug_build: bool,
}

/// Summary metadata of the booted XBE title.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TitleMeta {
    /// Fingerprint `(timedate << 32) | raw_entry`.
    pub fp: u64,
    /// Certificate title identifier.
    pub title_id: u32,
    /// XBE link timestamp.
    pub timedate: u32,
    /// Image base virtual address (typically `0x0001_0000`).
    pub base: u32,
    /// Size of the XBE headers in bytes.
    pub sizeof_headers: u32,
    /// Total virtual size of the image in bytes.
    pub sizeof_image: u32,
    /// Decoded entry point virtual address.
    pub entry: u32,
    /// Decoded kernel thunk table virtual address.
    pub kernel_thunk: u32,
    /// `true` if debug XOR keys decoded the entry point.
    pub debug_keys: bool,
    /// `true` if the header held an unencoded (plain) entry point.
    pub plain_entry: bool,
}

/// Parsed XBE header metadata, sections, libraries, and D3D library VA ranges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct XbeInfo {
    /// Core title metadata.
    pub meta: TitleMeta,
    /// Section headers in file order.
    pub sections: Vec<XbeSection>,
    /// Linked SDK library version records.
    pub libs: Vec<XbeLib>,
    /// Clamped `[lo, hi)` virtual address ranges of D3D/XGRPH library sections.
    pub lib_ranges: Vec<(u32, u32)>,
}

#[inline]
fn rd16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn rd32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn header_va_to_off(base: u32, hdr_len: usize, va: u32, len: usize) -> Option<usize> {
    if va < base {
        return None;
    }
    let off = (va - base) as usize;
    if off > hdr_len || len > hdr_len - off {
        return None;
    }
    Some(off)
}

fn read_name(src: &[u8]) -> String {
    let max = src.len().min(8);
    let end = src[..max].iter().position(|&b| b == 0).unwrap_or(max);
    src[..end].iter().map(|&b| char::from(b)).collect()
}

/// Validates section `[va, va + vsize)` against image `[base, base + size)`
/// and returns its clamped end address, or `None` if malformed.
#[must_use]
pub const fn img_section_end(base: u32, size: u32, va: u32, vsize: u32) -> Option<u32> {
    let img_end = (base as u64) + (size as u64);
    let sec_end = (va as u64) + (vsize as u64);
    if (va as u64) < (base as u64) || (va as u64) >= img_end || sec_end > u32::MAX as u64 {
        return None;
    }
    let clamped = if sec_end < img_end { sec_end } else { img_end };
    Some(clamped as u32)
}

/// Returns `true` if `name` names a D3D or XGRPH runtime library section
/// (`D3D*` excluding `D3DX*`, or `XGRPH*`).
#[must_use]
pub fn is_lib_section_name(name: &str) -> bool {
    if name.starts_with("XGRPH") {
        return true;
    }
    name.starts_with("D3D") && !name.starts_with("D3DX")
}

/// Computes the 64-bit guest XBE fingerprint `(timedate << 32) | raw_entry`
/// by reading the fixed header at [`XBE_HDR_VA`], or returns `0` if none is
/// mapped.
pub fn guest_fingerprint<F>(mut va_read: F) -> u64
where
    F: FnMut(u32, &mut [u8]) -> bool,
{
    let mut h = [0u8; XBE_MIN_HDR_LEN as usize];
    if !va_read(XBE_HDR_VA, &mut h) {
        return 0;
    }
    if rd32(&h, XO_MAGIC) != XBE_MAGIC {
        return 0;
    }
    (u64::from(rd32(&h, XO_TIMEDATE)) << 32) | u64::from(rd32(&h, XO_ENTRY))
}

/// Copies `sizeof_headers` bytes from [`XBE_HDR_VA`] into `buf`, returning the
/// number of bytes read or `0` if no valid XBE header is mapped.
pub fn read_guest_headers<F>(mut va_read: F, buf: &mut [u8]) -> usize
where
    F: FnMut(u32, &mut [u8]) -> bool,
{
    let min_len = XBE_MIN_HDR_LEN as usize;
    if buf.len() < min_len {
        return 0;
    }
    if !va_read(XBE_HDR_VA, &mut buf[..min_len]) {
        return 0;
    }
    if rd32(buf, XO_MAGIC) != XBE_MAGIC {
        return 0;
    }
    let soh = rd32(buf, XO_SIZEOF_HEADERS);
    if !(XBE_MIN_HDR_LEN..=XBE_HDR_MAX).contains(&soh) || (soh as usize) > buf.len() {
        return 0;
    }
    let len = soh as usize;
    if !va_read(XBE_HDR_VA, &mut buf[..len]) {
        return 0;
    }
    len
}

impl XbeInfo {
    /// Parses an XBE header byte slice (`hdr[0..sizeof_headers)`).
    ///
    /// # Errors
    ///
    /// Returns [`XbeError`] when the header is truncated, has an invalid magic
    /// word, has an out-of-range section/library table, or has an undecodable
    /// entry point.
    pub fn parse(hdr: &[u8]) -> Result<Self, XbeError> {
        if hdr.len() < XBE_MIN_HDR_LEN as usize {
            return Err(XbeError::Short);
        }
        if rd32(hdr, XO_MAGIC) != XBE_MAGIC {
            return Err(XbeError::Magic);
        }

        let base = rd32(hdr, XO_BASE);
        let sizeof_headers = rd32(hdr, XO_SIZEOF_HEADERS);
        let sizeof_image = rd32(hdr, XO_SIZEOF_IMAGE);
        let timedate = rd32(hdr, XO_TIMEDATE);
        let enc_entry = rd32(hdr, XO_ENTRY);
        let enc_thunk = rd32(hdr, XO_KERNEL_THUNK);
        let fp = (u64::from(timedate) << 32) | u64::from(enc_entry);

        let lo = u64::from(base);
        let hi = lo + u64::from(sizeof_image);
        let e_retail = enc_entry ^ XBE_ENTRY_KEY_RETAIL;
        let e_debug = enc_entry ^ XBE_ENTRY_KEY_DEBUG;

        let (entry, kernel_thunk, debug_keys, plain_entry) =
            if u64::from(e_retail) >= lo && u64::from(e_retail) < hi {
                (e_retail, enc_thunk ^ XBE_THUNK_KEY_RETAIL, false, false)
            } else if u64::from(e_debug) >= lo && u64::from(e_debug) < hi {
                (e_debug, enc_thunk ^ XBE_THUNK_KEY_DEBUG, true, false)
            } else if u64::from(enc_entry) >= lo && u64::from(enc_entry) < hi {
                (enc_entry, enc_thunk, false, true)
            } else {
                return Err(XbeError::Entry);
            };

        let cert = rd32(hdr, XO_CERT_ADDR);
        let title_id = header_va_to_off(base, hdr.len(), cert, CERT_TITLE_ID + 4)
            .map_or(0, |off| rd32(hdr, off + CERT_TITLE_ID));

        let nsec = rd32(hdr, XO_NSECTIONS) as usize;
        let sec_addr = rd32(hdr, XO_SECTIONS_ADDR);
        if nsec > XBE_MAX_SECTIONS {
            return Err(XbeError::Range);
        }
        let sec_bytes = nsec.checked_mul(SEC_HDR_SIZE).ok_or(XbeError::Range)?;
        let sec_off =
            header_va_to_off(base, hdr.len(), sec_addr, sec_bytes).ok_or(XbeError::Range)?;

        let mut sections = Vec::with_capacity(nsec);
        let mut lib_ranges = Vec::new();
        for i in 0..nsec {
            let s = &hdr[sec_off + i * SEC_HDR_SIZE..];
            let flags = rd32(s, 0x00);
            let va = rd32(s, 0x04);
            let vsize = rd32(s, 0x08);
            let raw_off = rd32(s, 0x0C);
            let raw_size = rd32(s, 0x10);
            let name_va = rd32(s, 0x14);
            let name = header_va_to_off(base, hdr.len(), name_va, 1)
                .map_or_else(String::new, |noff| read_name(&hdr[noff..]));
            if lib_ranges.len() < XBE_MAX_LIB_RANGES
                && is_lib_section_name(&name)
                && let Some(end) = img_section_end(base, sizeof_image, va, vsize)
            {
                lib_ranges.push((va, end));
            }
            sections.push(XbeSection { name, flags, va, vsize, raw_off, raw_size });
        }

        let nlib = rd32(hdr, XO_NLIBS) as usize;
        let lib_addr = rd32(hdr, XO_LIBS_ADDR);
        if nlib > XBE_MAX_LIBS {
            return Err(XbeError::Range);
        }
        let lib_bytes = nlib.checked_mul(LIB_SIZE).ok_or(XbeError::Range)?;
        let lib_off =
            header_va_to_off(base, hdr.len(), lib_addr, lib_bytes).ok_or(XbeError::Range)?;

        let mut libs = Vec::with_capacity(nlib);
        for i in 0..nlib {
            let l = &hdr[lib_off + i * LIB_SIZE..];
            let name = read_name(&l[..8]);
            let major = rd16(l, 8);
            let minor = rd16(l, 10);
            let build = rd16(l, 12);
            let flags = rd16(l, 14);
            let qfe = flags & 0x1FFF;
            let debug_build = (flags & 0x8000) != 0;
            libs.push(XbeLib { name, major, minor, build, qfe, debug_build });
        }

        let meta = TitleMeta {
            fp,
            title_id,
            timedate,
            base,
            sizeof_headers,
            sizeof_image,
            entry,
            kernel_thunk,
            debug_keys,
            plain_entry,
        };
        Ok(Self { meta, sections, libs, lib_ranges })
    }

    /// Reads the XBE headers mapped at [`XBE_HDR_VA`] through `va_read`,
    /// parses them, and validates that `sizeof_image <= XBE_MAX_IMAGE`.
    ///
    /// # Errors
    ///
    /// Returns [`XbeError`] if the headers cannot be read, fail parsing, or
    /// declare an image larger than [`XBE_MAX_IMAGE`].
    pub fn read_guest<F>(va_read: F) -> Result<Self, XbeError>
    where
        F: FnMut(u32, &mut [u8]) -> bool,
    {
        let mut buf = vec![0u8; XBE_HDR_MAX as usize];
        let len = read_guest_headers(va_read, &mut buf);
        if len == 0 {
            return Err(XbeError::Short);
        }
        let info = Self::parse(&buf[..len])?;
        if info.meta.sizeof_image > XBE_MAX_IMAGE {
            return Err(XbeError::Range);
        }
        Ok(info)
    }

    /// Finds the first section with exact name `name`.
    #[must_use]
    pub fn find_section(&self, name: &str) -> Option<&XbeSection> {
        self.sections.iter().find(|s| s.name == name)
    }

    /// Finds the first SDK library entry with exact name `name`.
    #[must_use]
    pub fn find_lib(&self, name: &str) -> Option<&XbeLib> {
        self.libs.iter().find(|l| l.name == name)
    }

    /// Returns the title's Direct3D library record (`"D3D8"`, falling back to
    /// `"D3D8LTCG"`).
    #[must_use]
    pub fn d3d_lib(&self) -> Option<&XbeLib> {
        self.find_lib("D3D8").or_else(|| self.find_lib("D3D8LTCG"))
    }

    /// Finds the section covering virtual address `va`.
    #[must_use]
    pub fn section_at(&self, va: u32) -> Option<&XbeSection> {
        self.sections.iter().find(|s| va >= s.va && va - s.va < s.vsize)
    }

    /// Returns `true` if `va` falls within a D3D or XGRPH library section.
    #[must_use]
    pub fn in_lib(&self, va: u32) -> bool {
        self.lib_ranges.iter().any(|&(lo, hi)| va >= lo && va < hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u32(buf: &mut [u8], off: usize, v: u32) {
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn write_u16(buf: &mut [u8], off: usize, v: u16) {
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn make_synthetic_xbe(retail: bool, plain: bool) -> Vec<u8> {
        let base = XBE_HDR_VA;
        let hdr_len = 0x400usize;
        let mut h = vec![0u8; hdr_len];

        write_u32(&mut h, XO_MAGIC, XBE_MAGIC);
        write_u32(&mut h, XO_BASE, base);
        write_u32(&mut h, XO_SIZEOF_HEADERS, hdr_len as u32);
        write_u32(&mut h, XO_SIZEOF_IMAGE, 0x0010_0000);
        write_u32(&mut h, XO_TIMEDATE, 0x3F00_1234);

        let raw_entry = base + 0x2000;
        let raw_thunk = base + 0x3000;
        let (enc_entry, enc_thunk) = if plain {
            (raw_entry, raw_thunk)
        } else if retail {
            (raw_entry ^ XBE_ENTRY_KEY_RETAIL, raw_thunk ^ XBE_THUNK_KEY_RETAIL)
        } else {
            (raw_entry ^ XBE_ENTRY_KEY_DEBUG, raw_thunk ^ XBE_THUNK_KEY_DEBUG)
        };
        write_u32(&mut h, XO_ENTRY, enc_entry);
        write_u32(&mut h, XO_KERNEL_THUNK, enc_thunk);

        // Certificate at offset 0x180
        let cert_off = 0x180usize;
        write_u32(&mut h, XO_CERT_ADDR, base + cert_off as u32);
        write_u32(&mut h, cert_off + CERT_TITLE_ID, 0x4D53_0004);

        // Two sections at offset 0x200: ".text" and "D3D"
        let sec_off = 0x200usize;
        let names_off = 0x300usize;
        h[names_off..names_off + 6].copy_from_slice(b".text\0");
        h[names_off + 8..names_off + 12].copy_from_slice(b"D3D\0");

        write_u32(&mut h, XO_NSECTIONS, 2);
        write_u32(&mut h, XO_SECTIONS_ADDR, base + sec_off as u32);

        // Section 0: .text
        write_u32(&mut h, sec_off, XBE_SEC_EXECUTABLE | XBE_SEC_PRELOAD);
        write_u32(&mut h, sec_off + 4, base + 0x1000);
        write_u32(&mut h, sec_off + 8, 0x4000);
        write_u32(&mut h, sec_off + 0x14, base + names_off as u32);

        // Section 1: D3D
        let s1 = sec_off + SEC_HDR_SIZE;
        write_u32(&mut h, s1, XBE_SEC_EXECUTABLE | XBE_SEC_PRELOAD);
        write_u32(&mut h, s1 + 4, base + 0x5000);
        write_u32(&mut h, s1 + 8, 0x8000);
        write_u32(&mut h, s1 + 0x14, base + (names_off + 8) as u32);

        // One library at offset 0x340: D3D8LTCG build 5659
        let lib_off = 0x340usize;
        write_u32(&mut h, XO_NLIBS, 1);
        write_u32(&mut h, XO_LIBS_ADDR, base + lib_off as u32);
        h[lib_off..lib_off + 8].copy_from_slice(b"D3D8LTCG");
        write_u16(&mut h, lib_off + 8, 1);
        write_u16(&mut h, lib_off + 10, 0);
        write_u16(&mut h, lib_off + 12, 5659);
        write_u16(&mut h, lib_off + 14, 0x8001);

        h
    }

    #[test]
    fn parses_retail_debug_and_plain_xbe_headers_over_guest_va() {
        for (retail, plain) in [(true, false), (false, false), (false, true)] {
            let hdr = make_synthetic_xbe(retail, plain);
            let read = |va: u32, dst: &mut [u8]| -> bool {
                if va < XBE_HDR_VA {
                    return false;
                }
                let off = (va - XBE_HDR_VA) as usize;
                if off + dst.len() > hdr.len() {
                    return false;
                }
                dst.copy_from_slice(&hdr[off..off + dst.len()]);
                true
            };

            let fp = guest_fingerprint(read);
            assert_ne!(fp, 0);

            let info = XbeInfo::read_guest(read).expect("parse guest XBE");
            assert_eq!(info.meta.fp, fp);
            assert_eq!(info.meta.title_id, 0x4D53_0004);
            assert_eq!(info.meta.timedate, 0x3F00_1234);
            assert_eq!(info.meta.entry, XBE_HDR_VA + 0x2000);
            assert_eq!(info.meta.kernel_thunk, XBE_HDR_VA + 0x3000);
            assert_eq!(info.meta.debug_keys, !retail && !plain);
            assert_eq!(info.meta.plain_entry, plain);

            assert_eq!(info.sections.len(), 2);
            assert_eq!(info.find_section(".text").expect(".text").vsize, 0x4000);
            assert!(info.in_lib(XBE_HDR_VA + 0x6000));
            assert!(!info.in_lib(XBE_HDR_VA + 0x2000));
            let d3d = info.d3d_lib().expect("D3D8LTCG");
            assert_eq!(d3d.build, 5659);
            assert!(d3d.debug_build);
            assert_eq!(d3d.qfe, 1);
        }
    }
}
