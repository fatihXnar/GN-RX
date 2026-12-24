"""Development and held-out parts of the real data (fixed on 2026-11-14).

The architecture screens choose on the development parts only; the held-out parts are read once,
after the architecture is frozen.
  MVTec AD      scripts/make_dev_split.py: half of the test images of every defect type (seed 0) are the
                development part (validation.pt of MVTec_256_dev), the other half the held-out test.
  Hyperspectral 7 of the 15 scenes (each family represented) for development, 8 held out (HSI_DEV, HSI_HELD).
"""
HSI_DEV = ["SanDiego/San_Diego", "ABU/abu-airport-1", "ABU/abu-airport-3", "ABU/abu-beach-1", "ABU/abu-beach-3",
           "ABU/abu-urban-1", "ABU/abu-urban-3"]
HSI_HELD = ["HYDICE_Urban/HYDICE-urban", "ABU/abu-airport-2", "ABU/abu-airport-4", "ABU/abu-beach-2",
            "ABU/abu-beach-4", "ABU/abu-urban-2", "ABU/abu-urban-4", "ABU/abu-urban-5"]
