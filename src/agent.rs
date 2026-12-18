//! Application-level gate; no tool transport exists in this crate.
pub const SYSTEM_PROMPT: &str = include_str!("../AGENT.md");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode { Plan, Build }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capability { ReadProject, EditProject, InspectCad, ExportCad, Launch, Network }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision { Allowed, NeedsExactApproval, Denied }

pub fn decide(mode: Mode, action: Capability, within_workspace: bool, runtime_ready: bool) -> Decision {
    use Capability::*;
    if !within_workspace { return Decision::Denied; }
    match (mode, action) {
        (_, ReadProject) => Decision::Allowed,
        (_, InspectCad | ExportCad | Launch) if !runtime_ready => Decision::Denied,
        (Mode::Plan, _) => Decision::Denied,
        (Mode::Build, EditProject | InspectCad) => Decision::Allowed,
        (Mode::Build, ExportCad | Launch | Network) => Decision::NeedsExactApproval,
    }
}
