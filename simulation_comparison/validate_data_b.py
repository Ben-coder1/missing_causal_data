"""Validate and fingerprint the saved R datasets before fitting TMLE-B."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replications', type=int, default=1000)
    parser.add_argument('--output', default='data_integrity.json')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / 'results' / 'tmle_b'
    expected_columns = ['ids', 'LO', 'LM1', 'LM2', 'RA', 'RL1', 'RL2', 'R', 'A', 'Y']
    fingerprints, errors = {}, []
    for replication in range(1, args.replications + 1):
        path = folder / 'data' / f'rep_{replication:04d}.csv.gz'
        try:
            payload = path.read_bytes()
            rows = list(csv.reader(io.StringIO(gzip.decompress(payload).decode())))
            if not rows or rows[0] != expected_columns or len(rows) != 2501:
                raise ValueError(f'Expected header and 2500 data rows; found {len(rows)-1} rows.')
            if any(len(row) != len(expected_columns) for row in rows[1:]):
                raise ValueError('Incomplete CSV row.')
            fingerprints[path.name] = hashlib.sha256(payload).hexdigest()
        except Exception as error:
            errors.append({'file': path.name, 'error': repr(error)})
    report = {'requested': args.replications, 'valid': len(fingerprints),
              'errors': errors, 'sha256': fingerprints}
    (folder / args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != 'sha256'}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
