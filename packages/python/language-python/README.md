# pie-language-python

The python language component of pie, as a wheel: one wasm that
`pie.server.Server` installs when this package is importable.

```bash
pip install "pie-server[python]"
```

The wasm is also what `install.sh` places under `<prefix>/share/pie/languages/python.wasm`;
`scripts/build-languages.sh` builds it here.
