import os
import rasterio

IN_FILES = [
    "t44pkb_20240207.img",
    "t44pkc_20240207.img",
    "t44plb_20240207.img",
    "t44plc_20240207.img",
    "t44qld_20240207.img",
    "t44plb_20230212.img",
    "t44pkb_20230212.img",
    "t44pkc_20230212.img",
    "t44plc_20230212.img",
    "t44qld_20230212.img",
    "t44pkb_20210227.img",
    "t44pkc_20210227.img",
    "t44plb_20210227.img",
    "t44plc_20210227.img",
    "t44qld_20210227.img",
    "t44pkb_20200218.img",
    "t44pkc_20200218.img",
    "t44plb_20200218.img",
    "t44plc_20200218.img",
    "t44qld_20200218.img"



]

OUT_DIR = "extracted_bands"
os.makedirs(OUT_DIR, exist_ok=True)

for f in IN_FILES:
    with rasterio.open(f) as src:
        profile = src.profile.copy()
        profile.update(driver="GTiff", count=1)

        for b in range(1, src.count + 1):
            out_path = os.path.join(OUT_DIR, f"{os.path.splitext(f)[0]}_band{b}.tif")
            data = src.read(b)

            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data, 1)

            print("Saved:", out_path)
