//! What a disc image holds, read without booting it.

use std::path::Path;

use xb_formats::{disc, xbe::Xbe, xdvdfs::Xdvdfs};

/// The title on a disc image, from its boot executable's certificate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscInfo {
    /// The title's name.
    pub title: String,
    /// The title's id.
    pub title_id: u32,
    /// The title's version.
    pub version: u32,
    /// The regions it may run in (bit mask).
    pub region: u32,
    /// When the executable was made (seconds since 1970). With the id and
    /// the version it tells one release of a title from another.
    pub built: u32,
}

/// Reads what `path` holds. It opens the image and its boot executable's
/// headers alone, so a large collection is listed in seconds.
///
/// # Errors
/// The image cannot be read, or has no boot executable with a certificate.
pub fn disc_info(path: &Path) -> Result<DiscInfo, String> {
    let image = disc::open(path).map_err(|e| e.to_string())?;
    let fs = Xdvdfs::open(image.source).map_err(|e| e.to_string())?;
    let entry = fs.lookup("\\default.xbe").map_err(|e| e.to_string())?;
    let xbe = Xbe::read(&fs.file_source(&entry)).map_err(|e| e.to_string())?;
    let cert = xbe.certificate.as_ref().ok_or("the executable has no certificate")?;
    Ok(DiscInfo {
        title: cert.title_name.clone(),
        title_id: cert.title_id,
        version: cert.version,
        region: cert.game_region,
        built: cert.timestamp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_that_is_no_disc_image_is_an_error() {
        let path = std::env::temp_dir().join(format!("xb-core-no-disc-{}", std::process::id()));
        std::fs::write(&path, b"not a disc").unwrap();
        assert!(disc_info(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
