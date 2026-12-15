import io
from pathlib import Path
from urllib.request import urlopen

import ee
import numpy as np


ee.Initialize(project="ml-learning-env")

AOI_BOUNDS = [78.44, 17.41, 78.48, 17.45]
AOI = ee.Geometry.Rectangle(AOI_BOUNDS)
COLLECTION = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
YEARS = (2018, 2023)
BANDS = ("B4", "B3", "B2", "B5")
OUTPUT_DIR = Path(__file__).resolve().parent
CRS = "EPSG:32644"

for year in YEARS:
    images = (
        COLLECTION.filterBounds(AOI)
        .filterDate(f"{year}-10-01", f"{year + 1}-01-01")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
    )
    image_count = images.size().getInfo()
    print(f"{year} Sentinel-2 image count: {image_count}")
    if image_count == 0:
        raise RuntimeError(f"No Sentinel-2 images found for {year}.")

    composite = images.median().select(BANDS).multiply(0.0001)
    download_url = composite.getDownloadURL(
        {
            "region": AOI,
            "scale": 10,
            "crs": CRS,
            "format": "NPY",
        }
    )
    with urlopen(download_url) as response:
        downloaded = np.load(io.BytesIO(response.read()), allow_pickle=False)

    if downloaded.dtype.names is not None:
        missing_bands = set(BANDS) - set(downloaded.dtype.names)
        if missing_bands:
            raise ValueError(
                f"Downloaded {year} composite is missing bands: "
                f"{sorted(missing_bands)}"
            )
        composite_array = np.stack(
            [downloaded[band] for band in BANDS],
            axis=-1,
        )
    elif downloaded.ndim == 3 and downloaded.shape[-1] == len(BANDS):
        composite_array = downloaded
    else:
        raise ValueError(
            f"Unexpected downloaded {year} composite shape: {downloaded.shape}"
        )

    output_path = OUTPUT_DIR / f"hussain_sagar_{year}_oct_dec.npy"
    np.save(output_path, np.asarray(composite_array, dtype=np.float32))
    print(
        f"Saved {year} composite to {output_path} "
        f"(bands: {', '.join(BANDS)}, shape: {composite_array.shape})"
    )
