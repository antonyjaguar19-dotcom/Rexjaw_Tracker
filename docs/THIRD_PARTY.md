# Third-party code

## Science-D-Visions Lens Distortion Plugin Kit (LDPK)

| | |
| --- | --- |
| Version | 2.14.0 (newest listed on the official page, "Latest Update 05/13/26") |
| Official page | https://www.3dequalizer.com/?site=tech_docs&id=110216_01 |
| Archive URL | https://www.3dequalizer.com/user_daten/sections/tech_docs/archives/ldpk-2.14.0.tgz |
| Page checked | 29 Nov 2026 |
| Vendored | **No.** The archive download was refused by this build machine's tool permission policy on 29 Nov 2026, so nothing from LDPK is in this repository. |
| Licence location | Would be `third_party/ldpk/` (the licence file shipped inside the archive, kept unmodified). Not present. |
| Permission status | Verbal approval from Science-D-Visions reported by the product owner on 29 Nov 2026; written confirmation pending. |

### Current state

The app uses RexJaw's own lens models (`rexjaw/core/lens/models.py`, C++ in
`cpp/modules/lens/`), written from published mathematical descriptions. The
parameter names and order follow the names the LDPK models use, so values typed
over from 3DE or the LDPK Nuke nodes land in the right fields. The exact
formulas have **not** been checked against LDPK (see HANDOFF_lens.md, "Known gaps").

`REXJAW_LENS_BACKEND=ldpk|native|numpy` already selects the implementation.
`ldpk` falls back to `native` with a log warning while `rexjaw._lens.HAS_LDPK`
is false.

### To vendor LDPK later

1. Download the archive yourself from the official page above. Do not use
   GitHub mirrors.
2. Unpack it unmodified into `third_party/ldpk/`, keeping the licence file and
   every copyright and authorship notice.
3. Add glue in `cpp/modules/lens/` (outside `third_party/`): compile the LDPK
   model classes, set `HAS_LDPK = true`, and route `use_ldpk=True` calls in
   `undistort` / `distort` / `grid` to them. The Python side needs no change.
4. Run `tests/test_phase2_models.py`. It compares the backends wherever both exist.
5. Update this file: date vendored, licence path, permission status.
