//! xbemu as an emuforge core library (`emuforge.h`): exports `emuforge_*` symbols, embedded
//! Xbox Controller S assets, and Xbox disc certificate identification.

use std::path::Path;

fn clean(bytes: &[u8]) -> Option<String> {
    let text: String = bytes
        .iter()
        .map(|&b| if (0x20..0x7f).contains(&b) { char::from(b) } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    (!text.is_empty()).then_some(text)
}

fn identify(path: &Path) -> Result<forge_c::Identity, String> {
    xb_formats::block::set_opener(forge_disc::opened::open);
    let info = xb_core::disc_info(path)?;
    let region = [(1, "NA"), (2, "JP"), (4, "EU")]
        .iter()
        .filter(|(bit, _)| info.region & bit != 0)
        .map(|(_, name)| *name)
        .collect::<Vec<_>>()
        .join(", ");
    Ok(forge_c::Identity {
        id: format!("{:08x}", info.title_id),
        label: clean(info.title.as_bytes()).or(Some(info.title)),
        serial: Some(format!("{:08X}", info.title_id)),
        region: (!region.is_empty()).then_some(region),
        version: Some(format!("{}", info.version)),
        header_skip: 0,
    })
}

const ASSETS: forge_c::Assets = forge_c::Assets {
    system_id: "xbox",
    system_name: "Xbox",
    controller_svg: Some(include_str!("../../../assets/controller/xbemu-controller.svg")),
    controller_layout: Some(include_str!("../../../assets/controller/xbemu-layout.toml")),
    icon_png: Some(include_bytes!("../../../packaging/linux/xbemu.png")),
    license: "GPL-3.0-or-later",
    repository: "emuforge/xbemu",
    identify: Some(identify),
};

forge_c::export!(xbemu::CORE, ASSETS);
