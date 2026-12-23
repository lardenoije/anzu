# Configuration reference

anzu reads all settings from one YAML file. `anzu init study.yaml` writes the template below: every setting, its default and what it does. Only `project`, `output_dir` and the inputs of each sample are required; every other setting can be left out, and then has the default shown here.

- Relative paths are resolved against the configuration file's folder.
- Unknown keys are errors, so a misspelled setting is reported rather than ignored.
- `anzu run` records which settings each step reads, and reruns a step when one of them changes ([tutorial](tutorial.md#7-run-anzu)).
- Why each default was chosen is explained in [methods and design choices](methods.md).

This page is generated from the code when the site is built, so it matches the installed version of anzu.

<!-- anzu-config-template -->
