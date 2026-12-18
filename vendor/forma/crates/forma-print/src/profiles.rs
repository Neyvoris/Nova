//! Verified FDM, MSLA, and SLS printer profiles, material/filament profiles,
//! and CNC Kitchen / Voron M2–M5 heat-set insert specifications.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Tech {
    Fdm,
    Msla,
    Sls,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kinematics {
    Bedslinger,
    CoreXy,
    FlyingGantryCoreXy,
    CoreXyToolchanger,
    DualNozzleCoreXy,
    TiltReleaseLcd,
    MaskedSla,
    LaserPowderBed,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ExclusionZone {
    pub name: &'static str,
    /// Coordinates in physical bed space `[0..physical_bed_mm[0], 0..physical_bed_mm[1]]`
    pub x_min_mm: f64,
    pub y_min_mm: f64,
    pub x_max_mm: f64,
    pub y_max_mm: f64,
    pub z_min_mm: f64,
    pub z_max_mm: Option<f64>,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PurgeModel {
    pub supported: bool,
    pub purge_volume_mm3_per_swap: f64,
    pub purge_mass_g_per_swap: f64,
    pub swap_time_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PrinterProfile {
    pub id: &'static str,
    pub name: &'static str,
    pub manufacturer: &'static str,
    pub tech: Tech,
    pub kinematics: Kinematics,
    /// Usable build volume `[X, Y, Z]` in mm
    pub build_volume_mm: [f64; 3],
    /// Physical bed footprint `[X, Y]` in mm
    pub physical_bed_mm: [f64; 2],
    /// Origin offset of usable XY box inside physical bed `[X, Y]` in mm
    pub usable_origin_offset_mm: [f64; 2],
    pub exclusion_zones: &'static [ExclusionZone],
    /// Supported nozzle diameters in mm (empty for MSLA/SLS)
    pub nozzle_diameters_mm: &'static [f64],
    /// Default nozzle diameter (FDM) or effective beam/feature size in mm
    pub default_nozzle_mm: f64,
    /// XY resolution `[x_mm, y_mm]`
    pub xy_resolution_mm: [f64; 2],
    /// `[min_layer_mm, max_layer_mm]`
    pub layer_height_range_mm: [f64; 2],
    pub default_layer_height_mm: f64,
    pub enclosed: bool,
    pub heated_chamber_c: Option<u16>,
    pub max_nozzle_temp_c: Option<u16>,
    pub max_bed_temp_c: Option<u16>,
    pub hardened_nozzle: bool,
    pub multi_material_slots: u16,
    pub toolheads: u16,
    pub purge: PurgeModel,
    /// Max printable overhang angle from vertical in degrees (90.0 = no overhang limit / SLS)
    pub default_overhang_deg: f64,
    pub min_wall_mm: f64,
    pub min_clearance_mm: f64,
    pub max_bridge_mm: f64,
    pub notes: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct MaterialProfile {
    pub id: &'static str,
    pub name: &'static str,
    pub tech: Tech,
    pub density_g_cm3: f64,
    pub nozzle_temp_c: Option<[u16; 2]>,
    pub bed_temp_c: Option<[u16; 2]>,
    pub chamber_temp_c: Option<u16>,
    pub requires_enclosure: bool,
    pub requires_hardened_nozzle: bool,
    pub shrinkage_pct: f64,
    pub max_bridge_mm: f64,
    /// Max safe overhang angle from vertical in degrees
    pub max_overhang_deg: f64,
    pub min_wall_mm: f64,
    pub min_clearance_mm: f64,
    /// Maximum volumetric flow in mm^3/s (0.0 for non-extrusion MSLA/SLS)
    pub max_volumetric_flow_mm3_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct HeatInsertSpec {
    pub id: &'static str,
    pub thread: &'static str,
    pub insert_od_mm: f64,
    pub insert_length_mm: f64,
    pub pilot_hole_mm: f64,
    pub blind_depth_mm: f64,
    pub min_boss_od_mm: f64,
    pub chamfer_mm: f64,
    pub chamfer_deg: f64,
}

const BAMBU_CUTTER_ZONE: ExclusionZone = ExclusionZone {
    name: "front_left_cutter",
    x_min_mm: 0.0,
    y_min_mm: 0.0,
    x_max_mm: 18.0,
    y_max_mm: 28.0,
    z_min_mm: 0.0,
    z_max_mm: None,
    reason: "AMS filament cutter lever & stopper (18x28 mm front-left corner)",
};

const H2D_RIGHT_RESTRICTED: ExclusionZone = ExclusionZone {
    name: "right_nozzle_only_zone",
    x_min_mm: 325.0,
    y_min_mm: 0.0,
    x_max_mm: 350.0,
    y_max_mm: 320.0,
    z_min_mm: 0.0,
    z_max_mm: None,
    reason: "Right 25 mm strip unreachable by left nozzle",
};

const H2D_LEFT_RESTRICTED: ExclusionZone = ExclusionZone {
    name: "left_nozzle_only_zone",
    x_min_mm: 0.0,
    y_min_mm: 0.0,
    x_max_mm: 25.0,
    y_max_mm: 320.0,
    z_min_mm: 0.0,
    z_max_mm: None,
    reason: "Left 25 mm strip unreachable by right nozzle",
};

const BAMBU_P1S_EXCLUSIONS: &[ExclusionZone] = &[BAMBU_CUTTER_ZONE];
const H2D_SINGLE_EXCLUSIONS: &[ExclusionZone] = &[H2D_RIGHT_RESTRICTED];
const H2D_DUAL_EXCLUSIONS: &[ExclusionZone] = &[H2D_LEFT_RESTRICTED, H2D_RIGHT_RESTRICTED];

const BAMBU_NOZZLES: &[f64] = &[0.2, 0.4, 0.6, 0.8];
const PRUSA_NOZZLES: &[f64] = &[0.25, 0.4, 0.6, 0.8];
const VORON_NOZZLES: &[f64] = &[0.4, 0.6];
const K1C_NOZZLES: &[f64] = &[0.4];
const K2_NOZZLES: &[f64] = &[0.4, 0.6, 0.8];

const PURGE_BAMBU_AMS: PurgeModel = PurgeModel {
    supported: true,
    purge_volume_mm3_per_swap: 450.0,
    purge_mass_g_per_swap: 0.56,
    swap_time_s: 55.0,
};

const PURGE_H2D_DUAL: PurgeModel = PurgeModel {
    supported: true,
    purge_volume_mm3_per_swap: 50.0,
    purge_mass_g_per_swap: 0.06,
    swap_time_s: 5.0,
};

const PURGE_PRUSA_MMU3: PurgeModel = PurgeModel {
    supported: true,
    purge_volume_mm3_per_swap: 380.0,
    purge_mass_g_per_swap: 0.47,
    swap_time_s: 60.0,
};

const PURGE_PRUSA_XL: PurgeModel = PurgeModel {
    supported: true,
    purge_volume_mm3_per_swap: 40.0,
    purge_mass_g_per_swap: 0.05,
    swap_time_s: 8.0,
};

const PURGE_VORON_MMU: PurgeModel = PurgeModel {
    supported: true,
    purge_volume_mm3_per_swap: 400.0,
    purge_mass_g_per_swap: 0.50,
    swap_time_s: 60.0,
};

const PURGE_NONE: PurgeModel = PurgeModel {
    supported: false,
    purge_volume_mm3_per_swap: 0.0,
    purge_mass_g_per_swap: 0.0,
    swap_time_s: 0.0,
};

pub static PRINTERS: &[PrinterProfile] = &[
    PrinterProfile {
        id: "bambu_a1_mini",
        name: "Bambu Lab A1 mini",
        manufacturer: "Bambu Lab",
        tech: Tech::Fdm,
        kinematics: Kinematics::Bedslinger,
        build_volume_mm: [180.0, 180.0, 180.0],
        physical_bed_mm: [180.0, 180.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: BAMBU_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.04, 0.28],
        default_layer_height_mm: 0.20,
        enclosed: false,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(80),
        hardened_nozzle: false,
        multi_material_slots: 4,
        toolheads: 1,
        purge: PURGE_BAMBU_AMS,
        default_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "Compact bedslinger with AMS lite (4 slots) and stainless nozzle stock.",
    },
    PrinterProfile {
        id: "bambu_a1",
        name: "Bambu Lab A1",
        manufacturer: "Bambu Lab",
        tech: Tech::Fdm,
        kinematics: Kinematics::Bedslinger,
        build_volume_mm: [256.0, 256.0, 256.0],
        physical_bed_mm: [256.0, 256.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: BAMBU_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.04, 0.28],
        default_layer_height_mm: 0.20,
        enclosed: false,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(100),
        hardened_nozzle: false,
        multi_material_slots: 4,
        toolheads: 1,
        purge: PURGE_BAMBU_AMS,
        default_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "256 mm open-frame bedslinger with AMS lite (4 slots).",
    },
    PrinterProfile {
        id: "bambu_p1s",
        name: "Bambu Lab P1S",
        manufacturer: "Bambu Lab",
        tech: Tech::Fdm,
        kinematics: Kinematics::CoreXy,
        build_volume_mm: [256.0, 256.0, 256.0],
        physical_bed_mm: [256.0, 256.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: BAMBU_P1S_EXCLUSIONS,
        nozzle_diameters_mm: BAMBU_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.04, 0.28],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(100),
        hardened_nozzle: false,
        multi_material_slots: 16,
        toolheads: 1,
        purge: PURGE_BAMBU_AMS,
        default_overhang_deg: 50.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 22.0,
        notes: "Enclosed CoreXY with 18x28 mm front-left cutter exclusion zone.",
    },
    PrinterProfile {
        id: "bambu_x1c",
        name: "Bambu Lab X1 Carbon",
        manufacturer: "Bambu Lab",
        tech: Tech::Fdm,
        kinematics: Kinematics::CoreXy,
        build_volume_mm: [256.0, 256.0, 256.0],
        physical_bed_mm: [256.0, 256.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: BAMBU_P1S_EXCLUSIONS,
        nozzle_diameters_mm: BAMBU_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.04, 0.28],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(110),
        hardened_nozzle: true,
        multi_material_slots: 16,
        toolheads: 1,
        purge: PURGE_BAMBU_AMS,
        default_overhang_deg: 55.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.15,
        max_bridge_mm: 25.0,
        notes: "Enclosed CoreXY with hardened nozzle, LiDAR, and 18x28 mm cutter exclusion zone.",
    },
    PrinterProfile {
        id: "bambu_h2d_single",
        name: "Bambu Lab H2D (Single Nozzle)",
        manufacturer: "Bambu Lab",
        tech: Tech::Fdm,
        kinematics: Kinematics::DualNozzleCoreXy,
        build_volume_mm: [325.0, 320.0, 325.0],
        physical_bed_mm: [350.0, 320.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: H2D_SINGLE_EXCLUSIONS,
        nozzle_diameters_mm: BAMBU_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.04, 0.28],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: Some(65),
        max_nozzle_temp_c: Some(350),
        max_bed_temp_c: Some(120),
        hardened_nozzle: true,
        multi_material_slots: 16,
        toolheads: 1,
        purge: PURGE_BAMBU_AMS,
        default_overhang_deg: 55.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.15,
        max_bridge_mm: 25.0,
        notes: "H2D single-nozzle envelope (325x320x325 mm on 350x320 mm physical bed).",
    },
    PrinterProfile {
        id: "bambu_h2d_dual",
        name: "Bambu Lab H2D (Dual Nozzle)",
        manufacturer: "Bambu Lab",
        tech: Tech::Fdm,
        kinematics: Kinematics::DualNozzleCoreXy,
        build_volume_mm: [300.0, 320.0, 320.0],
        physical_bed_mm: [350.0, 320.0],
        usable_origin_offset_mm: [25.0, 0.0],
        exclusion_zones: H2D_DUAL_EXCLUSIONS,
        nozzle_diameters_mm: BAMBU_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.04, 0.28],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: Some(65),
        max_nozzle_temp_c: Some(350),
        max_bed_temp_c: Some(120),
        hardened_nozzle: true,
        multi_material_slots: 16,
        toolheads: 2,
        purge: PURGE_H2D_DUAL,
        default_overhang_deg: 55.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.15,
        max_bridge_mm: 25.0,
        notes: "H2D dual-nozzle overlap envelope (300x320x320 mm, 25 mm restricted edge strips).",
    },
    PrinterProfile {
        id: "prusa_mk4s",
        name: "Prusa MK4S",
        manufacturer: "Prusa Research",
        tech: Tech::Fdm,
        kinematics: Kinematics::Bedslinger,
        build_volume_mm: [250.0, 210.0, 220.0],
        physical_bed_mm: [250.0, 210.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: PRUSA_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.05, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: false,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(290),
        max_bed_temp_c: Some(120),
        hardened_nozzle: false,
        multi_material_slots: 5,
        toolheads: 1,
        purge: PURGE_PRUSA_MMU3,
        default_overhang_deg: 55.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.15,
        max_bridge_mm: 25.0,
        notes: "High-flow Nextruder with 360-deg cooling and optional MMU3 (5 slots).",
    },
    PrinterProfile {
        id: "prusa_core_one",
        name: "Prusa CORE One",
        manufacturer: "Prusa Research",
        tech: Tech::Fdm,
        kinematics: Kinematics::CoreXy,
        build_volume_mm: [250.0, 220.0, 270.0],
        physical_bed_mm: [250.0, 220.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: PRUSA_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.05, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: Some(55),
        max_nozzle_temp_c: Some(290),
        max_bed_temp_c: Some(120),
        hardened_nozzle: false,
        multi_material_slots: 5,
        toolheads: 1,
        purge: PURGE_PRUSA_MMU3,
        default_overhang_deg: 55.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.15,
        max_bridge_mm: 25.0,
        notes: "Enclosed CoreXY with active chamber temperature control (55 C) and MMU3 support.",
    },
    PrinterProfile {
        id: "prusa_xl",
        name: "Prusa XL (5-Toolhead)",
        manufacturer: "Prusa Research",
        tech: Tech::Fdm,
        kinematics: Kinematics::CoreXyToolchanger,
        build_volume_mm: [360.0, 360.0, 360.0],
        physical_bed_mm: [360.0, 360.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: PRUSA_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.05, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: false,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(290),
        max_bed_temp_c: Some(120),
        hardened_nozzle: false,
        multi_material_slots: 5,
        toolheads: 5,
        purge: PURGE_PRUSA_XL,
        default_overhang_deg: 50.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 22.0,
        notes: "Large-format 5-toolhead CoreXY toolchanger with minimal prime-tower waste.",
    },
    PrinterProfile {
        id: "voron_24_250",
        name: "Voron 2.4 (250)",
        manufacturer: "Voron Design",
        tech: Tech::Fdm,
        kinematics: Kinematics::FlyingGantryCoreXy,
        build_volume_mm: [250.0, 250.0, 250.0],
        physical_bed_mm: [250.0, 250.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: VORON_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.08, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(110),
        hardened_nozzle: true,
        multi_material_slots: 8,
        toolheads: 1,
        purge: PURGE_VORON_MMU,
        default_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "Enclosed flying-gantry CoreXY (250 mm spec), ERCF/BoxTurtle compatible.",
    },
    PrinterProfile {
        id: "voron_24_300",
        name: "Voron 2.4 (300)",
        manufacturer: "Voron Design",
        tech: Tech::Fdm,
        kinematics: Kinematics::FlyingGantryCoreXy,
        build_volume_mm: [300.0, 300.0, 300.0],
        physical_bed_mm: [300.0, 300.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: VORON_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.08, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(110),
        hardened_nozzle: true,
        multi_material_slots: 8,
        toolheads: 1,
        purge: PURGE_VORON_MMU,
        default_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "Enclosed flying-gantry CoreXY (300 mm spec).",
    },
    PrinterProfile {
        id: "voron_24_350",
        name: "Voron 2.4 (350)",
        manufacturer: "Voron Design",
        tech: Tech::Fdm,
        kinematics: Kinematics::FlyingGantryCoreXy,
        build_volume_mm: [350.0, 350.0, 350.0],
        physical_bed_mm: [350.0, 350.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: VORON_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.08, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(110),
        hardened_nozzle: true,
        multi_material_slots: 8,
        toolheads: 1,
        purge: PURGE_VORON_MMU,
        default_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "Enclosed flying-gantry CoreXY (350 mm spec).",
    },
    PrinterProfile {
        id: "creality_k1c",
        name: "Creality K1C",
        manufacturer: "Creality",
        tech: Tech::Fdm,
        kinematics: Kinematics::CoreXy,
        build_volume_mm: [220.0, 220.0, 250.0],
        physical_bed_mm: [220.0, 220.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: K1C_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.10, 0.35],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: Some(300),
        max_bed_temp_c: Some(100),
        hardened_nozzle: true,
        multi_material_slots: 1,
        toolheads: 1,
        purge: PURGE_NONE,
        default_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "Enclosed single-spool CoreXY with tri-metal Unicorn hardened nozzle.",
    },
    PrinterProfile {
        id: "creality_k2_plus",
        name: "Creality K2 Plus",
        manufacturer: "Creality",
        tech: Tech::Fdm,
        kinematics: Kinematics::CoreXy,
        build_volume_mm: [350.0, 350.0, 350.0],
        physical_bed_mm: [350.0, 350.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: K2_NOZZLES,
        default_nozzle_mm: 0.4,
        xy_resolution_mm: [0.05, 0.05],
        layer_height_range_mm: [0.05, 0.30],
        default_layer_height_mm: 0.20,
        enclosed: true,
        heated_chamber_c: Some(60),
        max_nozzle_temp_c: Some(350),
        max_bed_temp_c: Some(120),
        hardened_nozzle: true,
        multi_material_slots: 16,
        toolheads: 1,
        purge: PURGE_BAMBU_AMS,
        default_overhang_deg: 50.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_bridge_mm: 20.0,
        notes: "Large-format CoreXY with 60 C heated chamber and 16-slot CFS.",
    },
    PrinterProfile {
        id: "elegoo_mars_5_ultra",
        name: "Elegoo Mars 5 Ultra",
        manufacturer: "Elegoo",
        tech: Tech::Msla,
        kinematics: Kinematics::TiltReleaseLcd,
        build_volume_mm: [153.36, 77.76, 165.0],
        physical_bed_mm: [153.36, 77.76],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: &[],
        default_nozzle_mm: 0.05,
        xy_resolution_mm: [0.018, 0.018],
        layer_height_range_mm: [0.01, 0.20],
        default_layer_height_mm: 0.05,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: None,
        max_bed_temp_c: None,
        hardened_nozzle: false,
        multi_material_slots: 1,
        toolheads: 1,
        purge: PURGE_NONE,
        default_overhang_deg: 30.0,
        min_wall_mm: 1.00,
        min_clearance_mm: 0.15,
        max_bridge_mm: 2.5,
        notes: "9K tilt-release MSLA resin printer (18 um XY pixel pitch).",
    },
    PrinterProfile {
        id: "elegoo_saturn_4_ultra",
        name: "Elegoo Saturn 4 Ultra",
        manufacturer: "Elegoo",
        tech: Tech::Msla,
        kinematics: Kinematics::TiltReleaseLcd,
        build_volume_mm: [218.88, 122.88, 220.0],
        physical_bed_mm: [218.88, 122.88],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: &[],
        default_nozzle_mm: 0.05,
        xy_resolution_mm: [0.019, 0.024],
        layer_height_range_mm: [0.01, 0.20],
        default_layer_height_mm: 0.05,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: None,
        max_bed_temp_c: None,
        hardened_nozzle: false,
        multi_material_slots: 1,
        toolheads: 1,
        purge: PURGE_NONE,
        default_overhang_deg: 30.0,
        min_wall_mm: 1.00,
        min_clearance_mm: 0.15,
        max_bridge_mm: 2.5,
        notes: "12K tilt-release MSLA resin printer (19x24 um XY pixel pitch).",
    },
    PrinterProfile {
        id: "formlabs_form_4",
        name: "Formlabs Form 4",
        manufacturer: "Formlabs",
        tech: Tech::Msla,
        kinematics: Kinematics::MaskedSla,
        build_volume_mm: [200.0, 125.0, 210.0],
        physical_bed_mm: [200.0, 125.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: &[],
        default_nozzle_mm: 0.05,
        xy_resolution_mm: [0.050, 0.050],
        layer_height_range_mm: [0.025, 0.20],
        default_layer_height_mm: 0.05,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: None,
        max_bed_temp_c: None,
        hardened_nozzle: false,
        multi_material_slots: 1,
        toolheads: 1,
        purge: PURGE_NONE,
        default_overhang_deg: 30.0,
        min_wall_mm: 1.00,
        min_clearance_mm: 0.10,
        max_bridge_mm: 3.0,
        notes: "Low Force Display (LFD) masked SLA resin printer (50 um XY).",
    },
    PrinterProfile {
        id: "formlabs_fuse_1p",
        name: "Formlabs Fuse 1+",
        manufacturer: "Formlabs",
        tech: Tech::Sls,
        kinematics: Kinematics::LaserPowderBed,
        build_volume_mm: [165.0, 165.0, 300.0],
        physical_bed_mm: [165.0, 165.0],
        usable_origin_offset_mm: [0.0, 0.0],
        exclusion_zones: &[],
        nozzle_diameters_mm: &[],
        default_nozzle_mm: 0.11,
        xy_resolution_mm: [0.110, 0.110],
        layer_height_range_mm: [0.11, 0.11],
        default_layer_height_mm: 0.11,
        enclosed: true,
        heated_chamber_c: None,
        max_nozzle_temp_c: None,
        max_bed_temp_c: None,
        hardened_nozzle: false,
        multi_material_slots: 1,
        toolheads: 1,
        purge: PURGE_NONE,
        default_overhang_deg: 90.0,
        min_wall_mm: 0.80,
        min_clearance_mm: 0.50,
        max_bridge_mm: 165.0,
        notes: "Powder-bed SLS PA12 printer; self-supporting powder bed (no overhang/island limits).",
    },
];

pub static MATERIALS: &[MaterialProfile] = &[
    MaterialProfile {
        id: "PLA",
        name: "PLA",
        tech: Tech::Fdm,
        density_g_cm3: 1.24,
        nozzle_temp_c: Some([195, 225]),
        bed_temp_c: Some([55, 65]),
        chamber_temp_c: None,
        requires_enclosure: false,
        requires_hardened_nozzle: false,
        shrinkage_pct: 0.30,
        max_bridge_mm: 25.0,
        max_overhang_deg: 50.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.20,
        max_volumetric_flow_mm3_s: 21.0,
    },
    MaterialProfile {
        id: "PETG",
        name: "PETG",
        tech: Tech::Fdm,
        density_g_cm3: 1.27,
        nozzle_temp_c: Some([225, 255]),
        bed_temp_c: Some([70, 85]),
        chamber_temp_c: None,
        requires_enclosure: false,
        requires_hardened_nozzle: false,
        shrinkage_pct: 0.40,
        max_bridge_mm: 18.0,
        max_overhang_deg: 45.0,
        min_wall_mm: 0.84,
        min_clearance_mm: 0.25,
        max_volumetric_flow_mm3_s: 16.0,
    },
    MaterialProfile {
        id: "ABS",
        name: "ABS",
        tech: Tech::Fdm,
        density_g_cm3: 1.05,
        nozzle_temp_c: Some([240, 270]),
        bed_temp_c: Some([95, 110]),
        chamber_temp_c: Some(45),
        requires_enclosure: true,
        requires_hardened_nozzle: false,
        shrinkage_pct: 0.60,
        max_bridge_mm: 12.0,
        max_overhang_deg: 45.0,
        min_wall_mm: 0.90,
        min_clearance_mm: 0.25,
        max_volumetric_flow_mm3_s: 18.0,
    },
    MaterialProfile {
        id: "ASA",
        name: "ASA",
        tech: Tech::Fdm,
        density_g_cm3: 1.07,
        nozzle_temp_c: Some([245, 275]),
        bed_temp_c: Some([95, 110]),
        chamber_temp_c: Some(50),
        requires_enclosure: true,
        requires_hardened_nozzle: false,
        shrinkage_pct: 0.55,
        max_bridge_mm: 12.0,
        max_overhang_deg: 45.0,
        min_wall_mm: 0.90,
        min_clearance_mm: 0.25,
        max_volumetric_flow_mm3_s: 18.0,
    },
    MaterialProfile {
        id: "TPU",
        name: "TPU 95A",
        tech: Tech::Fdm,
        density_g_cm3: 1.21,
        nozzle_temp_c: Some([215, 240]),
        bed_temp_c: Some([40, 60]),
        chamber_temp_c: None,
        requires_enclosure: false,
        requires_hardened_nozzle: false,
        shrinkage_pct: 0.80,
        max_bridge_mm: 8.0,
        max_overhang_deg: 40.0,
        min_wall_mm: 1.20,
        min_clearance_mm: 0.35,
        max_volumetric_flow_mm3_s: 4.5,
    },
    MaterialProfile {
        id: "PA_CF",
        name: "PA-CF (Carbon Fiber Nylon)",
        tech: Tech::Fdm,
        density_g_cm3: 1.18,
        nozzle_temp_c: Some([270, 300]),
        bed_temp_c: Some([85, 100]),
        chamber_temp_c: Some(60),
        requires_enclosure: true,
        requires_hardened_nozzle: true,
        shrinkage_pct: 0.30,
        max_bridge_mm: 15.0,
        max_overhang_deg: 45.0,
        min_wall_mm: 1.00,
        min_clearance_mm: 0.25,
        max_volumetric_flow_mm3_s: 12.0,
    },
    MaterialProfile {
        id: "RESIN_STD",
        name: "Standard Photopolymer Resin",
        tech: Tech::Msla,
        density_g_cm3: 1.15,
        nozzle_temp_c: None,
        bed_temp_c: None,
        chamber_temp_c: Some(25),
        requires_enclosure: true,
        requires_hardened_nozzle: false,
        shrinkage_pct: 1.20,
        max_bridge_mm: 2.5,
        max_overhang_deg: 30.0,
        min_wall_mm: 1.00,
        min_clearance_mm: 0.15,
        max_volumetric_flow_mm3_s: 0.0,
    },
    MaterialProfile {
        id: "RESIN_TOUGH",
        name: "Tough / Engineering Resin",
        tech: Tech::Msla,
        density_g_cm3: 1.18,
        nozzle_temp_c: None,
        bed_temp_c: None,
        chamber_temp_c: Some(25),
        requires_enclosure: true,
        requires_hardened_nozzle: false,
        shrinkage_pct: 1.00,
        max_bridge_mm: 3.0,
        max_overhang_deg: 30.0,
        min_wall_mm: 0.80,
        min_clearance_mm: 0.15,
        max_volumetric_flow_mm3_s: 0.0,
    },
    MaterialProfile {
        id: "SLS_PA12",
        name: "SLS Nylon 12 (PA12)",
        tech: Tech::Sls,
        density_g_cm3: 1.01,
        nozzle_temp_c: None,
        bed_temp_c: None,
        chamber_temp_c: Some(170),
        requires_enclosure: true,
        requires_hardened_nozzle: false,
        shrinkage_pct: 1.50,
        max_bridge_mm: 165.0,
        max_overhang_deg: 90.0,
        min_wall_mm: 0.80,
        min_clearance_mm: 0.50,
        max_volumetric_flow_mm3_s: 0.0,
    },
];

pub static HEAT_INSERTS: &[HeatInsertSpec] = &[
    HeatInsertSpec {
        id: "M2",
        thread: "M2",
        insert_od_mm: 3.2,
        insert_length_mm: 3.0,
        pilot_hole_mm: 3.2,
        blind_depth_mm: 4.0,
        min_boss_od_mm: 6.4,
        chamfer_mm: 0.4,
        chamfer_deg: 45.0,
    },
    HeatInsertSpec {
        id: "M2.5",
        thread: "M2.5",
        insert_od_mm: 3.6,
        insert_length_mm: 4.0,
        pilot_hole_mm: 3.6,
        blind_depth_mm: 5.0,
        min_boss_od_mm: 7.2,
        chamfer_mm: 0.4,
        chamfer_deg: 45.0,
    },
    HeatInsertSpec {
        id: "M3_voron",
        thread: "M3",
        insert_od_mm: 5.0,
        insert_length_mm: 4.0,
        pilot_hole_mm: 4.0,
        blind_depth_mm: 5.0,
        min_boss_od_mm: 8.5,
        chamfer_mm: 0.5,
        chamfer_deg: 45.0,
    },
    HeatInsertSpec {
        id: "M3_std",
        thread: "M3",
        insert_od_mm: 4.6,
        insert_length_mm: 5.7,
        pilot_hole_mm: 4.0,
        blind_depth_mm: 6.7,
        min_boss_od_mm: 8.5,
        chamfer_mm: 0.5,
        chamfer_deg: 45.0,
    },
    HeatInsertSpec {
        id: "M4",
        thread: "M4",
        insert_od_mm: 6.3,
        insert_length_mm: 8.1,
        pilot_hole_mm: 5.6,
        blind_depth_mm: 9.1,
        min_boss_od_mm: 11.0,
        chamfer_mm: 0.6,
        chamfer_deg: 45.0,
    },
    HeatInsertSpec {
        id: "M5",
        thread: "M5",
        insert_od_mm: 7.5,
        insert_length_mm: 9.5,
        pilot_hole_mm: 6.4,
        blind_depth_mm: 10.5,
        min_boss_od_mm: 13.0,
        chamfer_mm: 0.7,
        chamfer_deg: 45.0,
    },
];

fn normalize_key(s: &str) -> String {
    s.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| match c {
            '-' | ' ' | '/' => '_',
            _ => c,
        })
        .collect()
}

pub fn get_printer(id: &str) -> Option<&'static PrinterProfile> {
    let key = normalize_key(id);
    let canonical = match key.as_str() {
        "a1_mini" | "a1mini" => "bambu_a1_mini",
        "a1" => "bambu_a1",
        "p1s" => "bambu_p1s",
        "x1c" | "x1_carbon" | "bambu_x1_carbon" => "bambu_x1c",
        "h2d" | "h2d_single" => "bambu_h2d_single",
        "h2d_dual" => "bambu_h2d_dual",
        "mk4s" => "prusa_mk4s",
        "core_one" | "coreone" => "prusa_core_one",
        "xl" => "prusa_xl",
        "voron_2.4_250" | "voron_2_4_250" | "voron24_250" | "voron_24_250mm" => "voron_24_250",
        "voron_2.4_300" | "voron_2_4_300" | "voron24_300" | "voron_24_300mm" => "voron_24_300",
        "voron_2.4_350" | "voron_2_4_350" | "voron24_350" | "voron_24_350mm" => "voron_24_350",
        "k1c" => "creality_k1c",
        "k2_plus" | "k2plus" => "creality_k2_plus",
        "mars_5_ultra" | "mars5_ultra" | "mars5ultra" => "elegoo_mars_5_ultra",
        "saturn_4_ultra" | "saturn4_ultra" | "saturn4ultra" => "elegoo_saturn_4_ultra",
        "form_4" | "form4" => "formlabs_form_4",
        "fuse_1p" | "fuse_1+" | "fuse1p" | "fuse_1_plus" | "formlabs_fuse_1+" => "formlabs_fuse_1p",
        other => other,
    };
    PRINTERS.iter().find(|p| p.id == canonical)
}

pub fn list_printers(tech: Option<Tech>) -> Vec<&'static PrinterProfile> {
    PRINTERS
        .iter()
        .filter(|p| tech.is_none_or(|t| p.tech == t))
        .collect()
}

pub fn get_material(id: &str) -> Option<&'static MaterialProfile> {
    let key = normalize_key(id);
    let canonical = match key.as_str() {
        "pla" => "PLA",
        "petg" => "PETG",
        "abs" => "ABS",
        "asa" => "ASA",
        "tpu" | "tpu_95a" => "TPU",
        "pa_cf" | "pacf" => "PA_CF",
        "resin" | "resin_std" | "std_resin" => "RESIN_STD",
        "tough_resin" | "resin_tough" => "RESIN_TOUGH",
        "pa12" | "sls_pa12" => "SLS_PA12",
        _ => "",
    };
    if canonical.is_empty() {
        MATERIALS.iter().find(|m| normalize_key(m.id) == key)
    } else {
        MATERIALS.iter().find(|m| m.id == canonical)
    }
}

pub fn list_materials(tech: Option<Tech>) -> Vec<&'static MaterialProfile> {
    MATERIALS
        .iter()
        .filter(|m| tech.is_none_or(|t| m.tech == t))
        .collect()
}

pub fn get_heat_insert(id: &str) -> Option<&'static HeatInsertSpec> {
    let key = normalize_key(id);
    let canonical = match key.as_str() {
        "m2" => "M2",
        "m2.5" | "m2_5" => "M2.5",
        "m3" | "m3_voron" | "m3x5x4" => "M3_voron",
        "m3_std" | "m3_standard" => "M3_std",
        "m4" => "M4",
        "m5" => "M5",
        _ => "",
    };
    if canonical.is_empty() {
        HEAT_INSERTS.iter().find(|h| normalize_key(h.id) == key)
    } else {
        HEAT_INSERTS.iter().find(|h| h.id == canonical)
    }
}

pub fn list_heat_inserts() -> &'static [HeatInsertSpec] {
    HEAT_INSERTS
}

pub fn default_material_for_printer(printer: &PrinterProfile) -> &'static MaterialProfile {
    match printer.tech {
        Tech::Fdm => get_material("PLA").expect("PLA profile missing"),
        Tech::Msla => get_material("RESIN_STD").expect("RESIN_STD profile missing"),
        Tech::Sls => get_material("SLS_PA12").expect("SLS_PA12 profile missing"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_counts_and_unique_ids() {
        assert_eq!(PRINTERS.len(), 18);
        assert_eq!(MATERIALS.len(), 9);
        assert_eq!(HEAT_INSERTS.len(), 6);
        assert_eq!(list_printers(None).len(), 18);
        assert_eq!(list_printers(Some(Tech::Fdm)).len(), 14);
        assert_eq!(list_printers(Some(Tech::Msla)).len(), 3);
        assert_eq!(list_printers(Some(Tech::Sls)).len(), 1);
        assert_eq!(list_materials(Some(Tech::Fdm)).len(), 6);
        assert_materials_unique();
        assert_printers_unique();
    }

    fn assert_printers_unique() {
        let mut ids: Vec<&str> = PRINTERS.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), PRINTERS.len());
    }

    fn assert_materials_unique() {
        let mut ids: Vec<&str> = MATERIALS.iter().map(|m| m.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), MATERIALS.len());
    }

    #[test]
    fn test_aliases_and_normalization() {
        assert_eq!(get_printer("P1S").unwrap().id, "bambu_p1s");
        assert_eq!(get_printer("bambu-p1s").unwrap().id, "bambu_p1s");
        assert_eq!(get_printer("voron 2.4 350").unwrap().id, "voron_24_350");
        assert_eq!(get_printer("fuse 1+").unwrap().id, "formlabs_fuse_1p");
        assert_eq!(get_printer("h2d").unwrap().id, "bambu_h2d_single");
        assert_eq!(get_printer("h2d_dual").unwrap().id, "bambu_h2d_dual");
        assert!(get_printer("nonexistent").is_none());

        assert_eq!(get_material("pa-cf").unwrap().id, "PA_CF");
        assert_material_fields();
        assert_eq!(get_material("pa12").unwrap().id, "SLS_PA12");
        assert_eq!(get_material("resin").unwrap().id, "RESIN_STD");

        assert_eq!(get_heat_insert("m3").unwrap().id, "M3_voron");
        assert_eq!(get_heat_insert("M3-std").unwrap().id, "M3_std");
        assert_eq!(get_heat_insert("m2_5").unwrap().id, "M2.5");
        assert_eq!(list_heat_inserts().len(), 6);
    }

    fn assert_material_fields() {
        let pacf = get_material("PA_CF").unwrap();
        assert!(pacf.requires_enclosure);
        assert!(pacf.requires_hardened_nozzle);
    }

    #[test]
    fn test_exclusion_zones_and_defaults() {
        let p1s = get_printer("bambu_p1s").unwrap();
        assert_eq!(p1s.exclusion_zones.len(), 1);
        assert_eq!(p1s.exclusion_zones[0].x_max_mm, 18.0);
        assert_eq!(p1s.exclusion_zones[0].y_max_mm, 28.0);

        let h2d_dual = get_printer("bambu_h2d_dual").unwrap();
        assert_eq!(h2d_dual.build_volume_mm, [300.0, 320.0, 320.0]);
        assert_eq!(h2d_dual.physical_bed_mm, [350.0, 320.0]);
        assert_eq!(h2d_dual.usable_origin_offset_mm, [25.0, 0.0]);
        assert_eq!(h2d_dual.exclusion_zones.len(), 2);

        let form4 = get_printer("formlabs_form_4").unwrap();
        assert_eq!(default_material_for_printer(form4).id, "RESIN_STD");
        let fuse = get_printer("formlabs_fuse_1p").unwrap();
        assert_eq!(default_material_for_printer(fuse).id, "SLS_PA12");
        assert_eq!(default_material_for_printer(p1s).id, "PLA");
    }

    #[test]
    fn test_voron_underscore_aliases() {
        assert_eq!(get_printer("voron_2_4_250").unwrap().id, "voron_24_250");
        assert_eq!(get_printer("voron_2_4_300").unwrap().id, "voron_24_300");
        assert_eq!(get_printer("voron_2_4_350").unwrap().id, "voron_24_350");
    }
}
