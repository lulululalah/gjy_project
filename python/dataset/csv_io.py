"""Byte-preserving reconstruction of a recorded training CSV and aircraft swap."""
import csv
import hashlib

import numpy as np

AUXILIARY_COLUMNS = {'minInnerLoopBoundaryDihedralMax', 'minInnerLoopBoundaryRightAngleDeviation',
    'hasValidInnerLoopBoundaryDihedral', 'innerLoopAllDihedralBelowThreshold',
    'hasInnerLoopInteriorBfsDepthAtMost2', 'hasSmallFlatInnerLoop', 'hasSmallRightAngleInnerLoop'}


def raw_fields(line):
    """Keep original quoting/numeric spellings while splitting a single CSV record."""
    body = line.rstrip(b'\r\n')
    result, start, index, quoted = [], 0, 0, False
    while index < len(body):
        byte = body[index]
        if byte == 34:
            if quoted and index+1 < len(body) and body[index+1] == 34:
                index += 2
                continue
            quoted = not quoted
        elif byte == 44 and not quoted:
            result.append(body[start:index]);start=index+1
        index += 1
    if quoted:raise ValueError('Unclosed CSV quote')
    result.append(body[start:])
    return result, line[len(body):]


def csv_records(data):
    lines = data.splitlines(keepends=True)
    if not lines:
        raise ValueError('Empty CSV')
    header = next(csv.reader([lines[0].decode('utf-8-sig')]))
    if header[0] != 'graph_id' or header[-1] != 'label':
        raise ValueError('Expected graph_id first and label last')
    required = ['model_name', 'id', 'label']
    if not set(required) <= set(header):
        raise ValueError('Missing face identity columns')
    records = []
    for line in lines[1:]:
        row = next(csv.reader([line.decode('utf-8')]))
        if len(row) != len(header):
            raise ValueError('Expected one complete face record per physical CSV line')
        records.append((row, line))
    keys = [(row[header.index('model_name')], int(row[header.index('id')])) for row, _ in records]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate model/face identity')
    return header, lines[0], records


def restore_training_csv(data, changes, expected_sha256):
    header, first, records = csv_records(data)
    patches = {(row['model_name'], int(row['face_id'])): row for row in changes}
    if len(patches) != len(changes):
        raise ValueError('Duplicate label restoration entry')
    output, applied = [first], set()
    for row, line in records:
        key = row[header.index('model_name')], int(row[header.index('id')])
        if key in patches:
            change = patches[key]
            if int(row[-1]) != int(change['new_label']):
                raise ValueError(f'Current label differs from restoration record: {key}')
            body = line.rstrip(b'\r\n')
            prefix, separator, label = body.rpartition(b',')
            if label != str(change['new_label']).encode('ascii'):
                raise ValueError('Unexpected label encoding; refusing to reserialize geometry')
            line = prefix+separator+str(change['old_label']).encode('ascii')+line[len(body):]
            applied.add(key)
        output.append(line)
    if applied != set(patches):
        raise ValueError('Some restoration entries have no matching face')
    result = b''.join(output)
    if hashlib.sha256(result).hexdigest() != expected_sha256:
        raise ValueError('Reconstructed CSV does not match the recorded original SHA256')
    return result


def exchange_csv_bytes(train, test, incoming, seed=123, outgoing=None):
    header, first, train_rows = csv_records(train)
    test_header, _, test_rows = csv_records(test)
    if (set(header)^set(test_header))-AUXILIARY_COLUMNS:
        raise ValueError('Train/test model input schemas differ')
    union = header[:-1]+[name for name in test_header[:-1] if name not in header]+['label']
    column = header.index('model_name')
    train_names = {row[column] for row, _ in train_rows}
    test_names = {row[column] for row, _ in test_rows}
    if train_names & test_names or incoming not in test_names:
        raise ValueError('Incoming aircraft must belong only to the original test set')
    if outgoing is None:
        outgoing = str(np.random.default_rng(seed).permutation(sorted(train_names))[0])
    elif outgoing not in train_names:
        raise ValueError('Outgoing aircraft must belong to the original training set')
    groups = {name: [] for name in train_names | test_names}
    for columns, records in [(header,train_rows),(test_header,test_rows)]:
        for row, line in records:
            fields, ending = raw_fields(line)
            if len(fields) != len(columns):raise ValueError('Raw CSV fields do not align')
            groups[row[columns.index('model_name')]].append((dict(zip(columns,fields)),ending))
    results = []
    for names in [(train_names-{outgoing}) | {incoming}, (test_names-{incoming}) | {outgoing}]:
        header_fields, ending = raw_fields(first)
        encoded = dict(zip(header,header_fields))
        encoded.update({name:name.encode('utf-8') for name in union if name not in encoded})
        lines = [b','.join(encoded[name] for name in union)+ending]
        for graph_id, name in enumerate(sorted(names)):
            for fields, ending in groups[name]:
                fields = {**fields,'graph_id':str(graph_id).encode('ascii')}
                lines.append(b','.join(fields.get(column,b'') for column in union)+ending)
        results.append(b''.join(lines))
    return results[0], results[1], outgoing
