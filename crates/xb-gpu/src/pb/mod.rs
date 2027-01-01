//! NV2A push-buffer decoding building blocks.
//!
//! Contains the DMA push-buffer stream decoder ([`pusher`]), Kelvin register
//! shadow ([`kelvin`]), surface-format value helpers ([`kvfmt`]), immediate
//! vertex-data decoder ([`vimm`]), and resource/texture/primitive stager
//! ([`pbres`]).

pub mod kelvin;
pub mod kvfmt;
pub mod pbdraw;
pub mod pbmode;
pub mod pbres;
pub mod pbstate;
pub mod pusher;
pub mod strips;
pub mod vimm;
