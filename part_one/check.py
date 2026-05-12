
import rasterio



with rasterio.open("Sentinel2_2021_36steps_Arkansas-0000000000-0000000000.tif") as src:
    print(src.descriptions[:10])   
    