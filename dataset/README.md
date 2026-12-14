# Test sequences

The benchmark uses eight standard CIF (352×288, YUV 4:2:0) sequences from the
[Xiph.org derf collection](https://media.xiph.org/video/derf/):
Akiyo, News, Hall monitor, Container, Foreman, Coastguard, Bus and Mobile.

They are **not** stored in this repository (≈330 MB). Download them with

```
python scripts/download_dataset.py
```

or place the `*_cif.y4m` files here manually. A different folder can be used by setting the
environment variable `STEGO_DATASET`.
