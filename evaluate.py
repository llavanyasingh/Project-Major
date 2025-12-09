# evaluate.py
import time
import pandas as pd

def compare_models(detector1, detector2, data_config='coco128.yaml'):
    """
    Run ultralytics model.val for each detector. Returns a pandas DataFrame with the main metrics.
    """
    t0 = time.time()
    m1 = detector1.eval_on_dataset(data_config)
    t1 = time.time()
    m2 = detector2.eval_on_dataset(data_config)
    t2 = time.time()
    # ultralytics returns a dict with 'metrics', 'box' etc depending on version. Normalize common fields.
    def extract(m):
        d = {}
        if isinstance(m, dict):
            # typical ultralytics returns keys 'metrics' or direct maps
            for k in ['map50-95', 'map50', 'precision', 'recall']:
                if k in m:
                    d[k] = m[k]
            # try nested
            if 'metrics' in m:
                for k,v in m['metrics'].items():
                    d[k] = v
        return d
    r1 = extract(m1)
    r2 = extract(m2)
    df = pd.DataFrame([r1, r2], index=[detector1.model_name, detector2.model_name])
    df['eval_time_s'] = [t1 - t0, t2 - t1]
    return df
