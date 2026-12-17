# Golden harness

`scenarios.py` writes the scenarios of `../*.expected.json`; it is not
compiled with the driver.

The expected values are not hand-written, and this harness does not
regenerate them: a new scenario's expected file is written from a reviewed
run of the drivers.
