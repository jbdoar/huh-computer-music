# Contributing

Install the project and development dependencies from the repository root.

```sh
python -m pip install -e '.[live,data]'
python -m pip install -r dev_requirements.txt
python -m unittest discover -s tests
```

The live extra needs PortAudio on platforms where the sounddevice package does
not bundle it. To work with the example notebooks, install the additional
dependencies in `Demos/requirements.txt`.

Fork or clone `jbdoar/huh-computer-music`, create a feature branch, and use
pull requests to propose changes. See `README.org` for the public API and
examples.
