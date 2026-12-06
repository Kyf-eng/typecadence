"""Convert the verified source excerpts into local JSON Lines timing samples."""

import argparse
import csv
import itertools
import json
from decimal import Decimal
from pathlib import Path


DIRECTORY = Path(__file__).parent


def rows(path, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def cursor(start, end, basis):
    return {'start': int(Decimal(start)), 'end': int(Decimal(end)), 'basis': basis}


def sample(events, source, task, participant, name):
    ordered = sorted(events, key=lambda event: event[0])
    if not ordered:
        raise ValueError(f'Incomplete source session: {name}')
    origin = ordered[0][0]
    for seq, (time, kind, fields) in enumerate(ordered):
        event = {'schema_version': 1, 'source': source, 'task': task, 'participant': participant,
                 'session': name, 'seq': seq, 't_ms': round(float(time - origin), 3), 'kind': kind, **fields}
        selection = event.get('cursor')
        if selection and not 0 <= selection['start'] <= selection['end']:
            raise ValueError(f'Invalid selection in {name}: {selection}')
        yield event


def aalto(path):
    grouped = itertools.groupby(rows(path, '\t'), lambda row: row['TEST_SECTION_ID'])
    _, section = next(grouped)
    events = []
    for entry in section:
        down = int(entry['PRESS_TIME'])
        up = int(entry['RELEASE_TIME'])
        if up < down:
            raise ValueError('Aalto sample contains a release earlier than its press')
        fields = {'key': entry['LETTER'], 'key_code': int(entry['KEYCODE'])}
        events.extend([(down, 'key_down', fields), (up, 'key_up', fields)])
    return sample(events, 'aalto-136m', 'copy', 'aalto-001', 'aalto-001-copy')


def klicke(path, task):
    events = []
    for entry in itertools.islice(rows(path), 20):
        down = int(entry['DownTime'])
        up = int(entry['UpTime'])
        pressed, released = entry['DownEvent'], entry['UpEvent']
        if up < down or not pressed or not released:
            raise ValueError('KLiCKe sample contains an incomplete press / release row')
        if 'click' in pressed.lower():
            events.append((down, 'pointer', {'action': pressed}))
            continue
        events.extend([(down, 'key_down', {'key': pressed}), (up, 'key_up', {'key': released})])
        action = {'Input': 'insert', 'Remove/Cut': 'remove_or_cut'}.get(entry['Activity'])
        if action:
            point = entry['CursorPosition']
            fields = {'action': action, 'cursor': cursor(point, point, 'source_row')}
            if entry['TextChange']:
                fields['text'] = entry['TextChange']
            events.append((down, 'edit', fields))
    return sample(events, 'klicke', task, 'klicke-001', f'klicke-001-{task}')


def kupa(path, task):
    events = []
    held = set()
    for entry in itertools.islice(rows(path), 120):
        event_type = entry['type']
        if event_type == 'capture':
            continue
        fields = {}
        if entry['range_start'] and entry['range_end']:
            fields['cursor'] = cursor(entry['range_start'], entry['range_end'], 'at_event')
        if event_type in ('down', 'up'):
            fields.update(key=entry['key'], code=entry['key_code'])
            if entry['is_repeat']:
                fields['repeat'] = entry['is_repeat'] == 'True'
            fields['modifiers'] = [key for key in ('alt', 'ctrl', 'meta', 'shift') if entry[f'{key}_key'] == 'True']
            if event_type == 'down':
                held.add(entry['key_code'])
            else:
                held.discard(entry['key_code'])
            kind = f'key_{event_type}'
        elif event_type == 'click':
            kind = 'pointer'
        elif event_type in ('input', 'insert'):
            kind = 'edit'
            fields['action'] = 'buffer_update'
        else:
            continue
        events.append((Decimal(entry['time']), kind, fields))
        if len(events) >= 36 and not held:
            break
    else:
        raise ValueError(f'No complete short sequence for KUPA task {task}')
    return sample(events, 'kupa-keys', task, 'kupa-001', f'kupa-001-{task}')


def conijn(log, sessions):
    selected = next(rows(log))['fileno']
    session = next(entry for entry in rows(sessions) if entry['fileno'] == selected)
    task = {'Abstract': 'abstract', 'Argumentative': 'argument'}[session['task'].split()[0]]
    entries = list(itertools.islice((row for row in rows(log) if row['fileno'] == selected), 12))
    origin = min(int(row['time_start']) for row in entries)
    events = []
    for entry in entries:
        start, end = int(entry['time_start']), int(entry['time_end'])
        if end < start:
            raise ValueError('Conijn revision end is earlier than its start')
        fields = {'action': entry['action'], 'revision': {'is_revision': entry['revision'] == '1',
                  'immediate': entry['immediate'] == '1', 'end_ms': end - origin,
                  'inserted_chars': int(entry['n_ins_chars']), 'deleted_chars': int(entry['n_del_chars'])}}
        events.append((start, 'revision', fields))
    return sample(events, 'conijn-revisions', task, None, 'conijn-session-001')


def validate_timeline(stream):
    """Check the exported event order and the sample's key replay boundaries."""
    for _, group in itertools.groupby(stream, lambda row: row['session']):
        last_time = -1
        held = {}
        for seq, event in enumerate(group):
            if event['seq'] != seq or event['t_ms'] < last_time or (seq == 0 and event['t_ms'] != 0):
                raise ValueError(f'Invalid event order: {event}')
            last_time = event['t_ms']
            key = event.get('code', event.get('key_code', event.get('key')))
            if event['kind'] == 'key_down' and not event.get('repeat'):
                held[key] = held.get(key, 0) + 1
            elif event['kind'] == 'key_up':
                if not held.get(key):
                    raise ValueError(f'Unmatched sample release: {event}')
                held[key] -= 1
        if any(held.values()):
            raise ValueError(f'Incomplete sample press / release pairing: {held}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=DIRECTORY / '_raw')
    parser.add_argument('--out', type=Path, default=DIRECTORY / 'samples')
    args = parser.parse_args()
    raw = args.raw
    task1, task2 = raw / 'kupa-task1-prefix.csv', raw / 'kupa-task2-prefix.csv'
    if next(rows(task1))['id'] != next(rows(task2))['id']:
        raise ValueError('The two KUPA sample excerpts must start with the same participant')
    streams = {
        'aalto-136m': aalto(raw / 'aalto-participant.txt'),
        'klicke': itertools.chain(klicke(raw / 'klicke-copy-transcription.csv', 'copy'), klicke(raw / 'klicke-writing.csv', 'argument')),
        'kupa-keys': itertools.chain(kupa(task1, 'copy'), kupa(task2, 'free-writing')),
        'conijn-revisions': conijn(raw / 'conijn-log_info.csv', raw / 'conijn-session_info.csv'),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, stream in streams.items():
        events = list(stream)
        validate_timeline(events)
        output = args.out / f'{name}.jsonl'
        output.write_text(''.join(json.dumps(event, ensure_ascii=False) + '\n' for event in events), encoding='utf-8')
        print(f'{output.name}\t{len(events)} events\t{len({event["session"] for event in events})} sessions')


if __name__ == '__main__':
    main()
