"""Regenerate all v2 tables, 6 publication figures, 4 animations, and React web JSON."""

from __future__ import annotations

import argparse
from pathlib import Path

from .run_all_models import run_full_analysis_suite
from ..viz.animations import generate_all_animations
from ..viz.export_web_data import export_web_bundles
from ..viz.plots import generate_all_plots

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v2 models, plots, animations, and web data.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--plots-dir", default="assets/plots")
    parser.add_argument("--anim-dir", default="assets/animations")
    parser.add_argument("--tables-dir", default="data_processed")
    parser.add_argument("--web-data-dir", default="web/public/data")
    parser.add_argument("--skip-animations", action="store_true")
    args = parser.parse_args()

    tables_dir = Path(args.tables_dir)
    run_full_analysis_suite(Path(args.config), tables_dir=tables_dir)
    showcase_eid = generate_all_plots(tables_dir=tables_dir, plots_dir=Path(args.plots_dir))
    if not args.skip_animations:
        generate_all_animations(
            tables_dir=tables_dir,
            anim_dir=Path(args.anim_dir),
            showcase_event_id=showcase_eid,
        )
    export_web_bundles(tables_dir=tables_dir, out_dir=Path(args.web_data_dir))
    print("Complete v2 analysis, static figures, animations, and web JSON bundles regenerated!")


if __name__ == "__main__":
    main()
