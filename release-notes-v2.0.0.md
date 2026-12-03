## AVIRIS NetCDF to ENVI v2.0.0

- Detects NetCDF-4 products, sensors, and radiance or reflectance, with manual overrides.
- Exports a source orthorectified grid or native H?W, preserving spectra and verifiable coordinate metadata.
- Preserves standard ENVI HDR fields and additional NetCDF metadata. Optional removal of bad, deprecated, empty, or all-zero bands updates wavelengths, bandwidths, and display bands.

### Windows x64

Extract `AVIRIS-ENVI-Windows-x64.zip` and run `AVIRIS-ENVI/AVIRIS-ENVI.exe`. Keep `_internal` and the accompanying files in place. Use `SHA256SUMS.txt` to verify the ZIP. Direct conversion requires neither Python nor ENVI. QUAC requires a local license for the ENVI Atmospheric Correction Module.

### Validation

Six source tests passed. Both native and orthorectified outputs for AVIRIS-3 scene 6 were verified in ENVI 5.6. The EMIT and generic CF paths were exercised with synthetic samples.
