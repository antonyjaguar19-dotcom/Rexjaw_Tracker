"""Realistic lens setups shared by the Phase 2 tests."""
from rexjaw.core.lens import LensContext

S35 = dict(filmback_mm=(24.89, 14.0), pixel_aspect=1.0)

# model -> (params, context kwargs)
REALISTIC = {
    "classic": ({"Distortion": -0.05, "Anamorphic Squeeze": 1.0, "Curvature X": 0.01,
                 "Curvature Y": -0.01, "Quartic Distortion": 0.01},
                dict(width_px=1920, height_px=1080, focal_mm=32.0, center_offset_mm=(0.05, -0.03), **S35)),
    "radial_standard_deg4": ({"Distortion - Degree 2": -0.08, "U - Degree 2": 0.002, "V - Degree 2": -0.001,
                              "Quartic Distortion - Degree 4": 0.02, "U - Degree 4": 0.001,
                              "V - Degree 4": 0.0005, "Phi - Cylindric Direction": 30.0,
                              "B - Cylindric Bending": 0.01},
                             dict(width_px=4096, height_px=2160, focal_mm=18.0, center_offset_mm=(0.1, 0.05),
                                  filmback_mm=(28.25, 14.9))),
    # (its polynomial works on the rectilinear image, where the corners of a wide lens are far out)
    "radial_fisheye_deg8": ({"Distortion - Degree 2": -0.01, "Quartic Distortion - Degree 4": 0.0005,
                             "Degree 6": -0.00001, "Degree 8": 0.0000002},
                            dict(width_px=1920, height_px=1080, focal_mm=12.0, **S35)),
    "anamorphic_standard_deg4": ({"Cx02 - Degree 2": -0.07, "Cy02 - Degree 2": -0.03, "Cx22 - Degree 2": 0.01,
                                  "Cy22 - Degree 2": -0.02, "Cx04 - Degree 4": 0.01, "Cy04 - Degree 4": 0.005,
                                  "Cx24 - Degree 4": 0.002, "Cy24 - Degree 4": 0.003, "Cx44 - Degree 4": 0.001,
                                  "Cy44 - Degree 4": -0.001, "Lens Rotation": 0.5, "Squeeze-X": 1.0,
                                  "Squeeze-Y": 0.995},
                                 dict(width_px=2048, height_px=1716, focal_mm=40.0, filmback_mm=(22.0, 18.6),
                                      pixel_aspect=2.0)),
}
REALISTIC["anamorphic_deg6"] = (
    dict(REALISTIC["anamorphic_standard_deg4"][0], **{
        "Cx06 - Degree 6": 0.002, "Cy06 - Degree 6": -0.001, "Cx26 - Degree 6": 0.0005,
        "Cy26 - Degree 6": 0.0004, "Cx46 - Degree 6": -0.0003, "Cy46 - Degree 6": 0.0002,
        "Cx66 - Degree 6": 0.0001, "Cy66 - Degree 6": -0.0001}),
    REALISTIC["anamorphic_standard_deg4"][1])
REALISTIC["anamorphic_rescaled_deg4"] = (
    dict(REALISTIC["anamorphic_standard_deg4"][0], Rescale=0.97), REALISTIC["anamorphic_standard_deg4"][1])


def ctx_for(model: str) -> LensContext:
    return LensContext(**REALISTIC[model][1])
