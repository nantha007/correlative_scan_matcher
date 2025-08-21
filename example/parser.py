"""
Parser for the clf dataset.

Author
------
Nantha Kumar Sunder
"""

import numpy as np
from math_helpers import range_to_cart


def parse_dataset(dataset_path: str):
    """
    Parse the dataset and return a list of dictionaries, each containing a scan and a pose.

    Parameters
    ----------
    dataset_path : str
        The path to the dataset file.

    Returns
    -------
    list
        A list of dictionaries, each containing a scan and a pose.
        - scan: 2xN numpy array
        - pose: 3x1 numpy array
    """
    dataset = []
    with open(dataset_path, "r") as f:
        for line in f:
            tokens = line.split(" ")
            if len(tokens) == 0:
                continue
            if tokens[0] == "FLASER":
                data = {}
                num_readings = int(tokens[1])
                scans = np.array(tokens[2 : 2 + num_readings], dtype=np.float32)
                data["scan"] = range_to_cart(scans)
                x = float(tokens[2 + num_readings])
                y = float(tokens[3 + num_readings])
                theta = float(tokens[4 + num_readings])
                data["pose"] = np.array([x, y, theta])
                dataset.append(data)
    return dataset
