# Validating against Orekit / STK / GMAT

Status: **harness written and unit-tested on the Python side; the Orekit/STK runs themselves have not been executed by the authors.**
Everything below needs a machine with JDK 17 + Maven (Orekit) or an STK/GMAT install, and internet access once.

## 1. Same elements on both sides
```bash
python -m validation.export_ours --out validation/work --hours 24 --step 60 --n 3
# -> validation/work/constellation.tle, SAT-00-00.oem, SAT-00-01.oem, SAT-00-02.oem   (ours, SGP4 TEME)
```

## 2a. Orekit (SGP4 vs SGP4: the cleanest check)
```bash
git clone https://gitlab.orekit.org/orekit/orekit-data.git validation/orekit-data
cd validation/orekit
mvn -q compile exec:java -Dexec.args="../orekit-data ../work/constellation.tle ../work/orekit 24 60 3"
cd ../..
for s in SAT-00-00 SAT-00-01 SAT-00-02; do
  python -m validation.compare_oem validation/work/$s.oem validation/work/orekit/$s.oem --pos-tol-km 1.0 --vel-tol-ms 1.0
done
```
**What to expect (engineering judgement, not a measured result):** both implement Vallado's SGP4, so after 24 h the difference
should be metre-level and almost entirely along-track (WGS-72 vs WGS-84 constant choice and time-conversion details dominate).
If you see kilometres, suspect: TEME vs another frame, UTC vs TT/UT1 epoch handling, or a different gravity-constant set. The
comparison script prints the radial/along/cross split to help locate which.

## 2b. STK / GMAT
* STK: Satellite -> Propagator *SGP4* -> load `constellation.tle` (same epoch 2026-01-01 UTC); export the ephemeris as
  CCSDS OEM, frame *TEME of Date*, 60 s step, then run `validation.compare_oem` the same way.
* GMAT: import the TLE with the `SGP4` propagator (GMAT >= R2022a), write an `EphemerisFile` in `CCSDS-OEM` format.
* CDM check (collision probability): import our `*.cdm` (from `sim_common.ccsds_nav.export_cdm`) into the tool's conjunction module
  and compare TCA and miss distance; Pc differences of a factor 2-3 between tools using different covariance conventions are normal -
  compare the *method* (Foster 1992 vs Alfano) before drawing conclusions.

## 3. Acceptance criteria used in `docs/ROADMAP.md` (M1)
SGP4 position difference <= 1 km over 24 h (stretch: <= 100 m); TCA difference <= 1 s; miss-distance difference <= 5% on >= 10 public CDMs.
