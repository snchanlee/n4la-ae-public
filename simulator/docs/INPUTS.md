# Inputs and provenance

Paths below are relative to the repository root unless stated otherwise.

The simulator reads configuration and architecture metadata below `simulator/config/` and `simulator/inputs/`. These provide the six model shapes, recurrent-state sizes, core-area/PPA parameters, memory profiles, and the timing policy used by the archived scenario. They contain no model weights or user prompts.

The package's `reference/` tables are archived outputs, not simulator inputs. `reproduce.py` runs the model first and accesses those CSVs only for the subsequent numerical comparison. The full reference contains 5,400 rows.

Several numerical inputs originate from prior design and calibration work, including PPA tables, RTL-derived drain/timing parameters, and memory-model profiles. They are supplied to the analytical equations as fixed parameters. This package does not rerun those upstream tools and does not validate the underlying private RTL or hardware. Redistribution of every upstream parameter source should be reviewed before external publication.

The archive run and paper system table use different DRAM assumptions and quantizer-area accounting. See [the hardware assumptions](PAPER_HARDWARE.md) before treating a successful archived-table comparison as paper-parameter reproduction.

The scenario driver applies runtime overrides to inherited baseline configurations. Some inherited manifests still describe older capacity, attention, or core-count studies; those descriptions are not the effective scenario. After `report`, `<output>/config/effective_system.json` is the authoritative effective configuration; `<output>/config/scenario.json` records the sweep overrides. Relative CACTI config/report names retained in JSON document the calibration origin only; the original CACTI jobs and reports are not included or needed.

Run through `reproduce.py` without Python optimization (`-O` or `PYTHONOPTIMIZE`): validation assertions must remain enabled, and the entrypoint rejects optimized execution.
