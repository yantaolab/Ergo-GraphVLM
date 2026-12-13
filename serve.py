"""Launch the Ours ergonomic assessment dashboard."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', nargs='?', choices=('ours',), default='ours')
    parser.add_argument('--port', default=7870, type=int)
    args = parser.parse_args()

    runtime = ROOT / 'ours'
    runtime.mkdir(exist_ok=True)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
    os.environ.setdefault('YOLO_CONFIG_DIR', str(runtime / 'ultralytics'))
    os.environ.setdefault('GRADIO_TEMP_DIR', str(runtime / 'uploads'))
    sys.path.insert(0, str(ROOT / 'app'))

    import gra_APP8b_finetuned as app
    from report_entropy import frozen_vectorizers

    print(f'Loaded local ErgoKG with {len(app.get_ergo_evaluator().g):,} triples', flush=True)
    frozen_vectorizers()
    app.get_vlm_model()
    app.demo.launch(server_name='127.0.0.1', server_port=args.port, share=False, show_error=True)


if __name__ == '__main__':
    main()
