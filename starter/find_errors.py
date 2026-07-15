import csv

def find_worst_errors():
    labels = {}
    with open('../eot_data/english/labels.csv') as f:
        for r in csv.DictReader(f):
            labels[(r['turn_id'], r['pause_index'])] = r
            
    errors = []
    with open('mine.csv') as f:
        for r in csv.DictReader(f):
            key = (r['turn_id'], r['pause_index'])
            p_eot = float(r['p_eot'])
            label = labels[key]['label']
            
            # If the model was highly confident it was an EOT, but it was actually a HOLD
            if label == 'hold' and p_eot > 0.6:
                errors.append((p_eot, labels[key]['audio_file'], labels[key]['pause_start']))

    print("WORST FALSE CUTOFFS (Listen to these!):")
    for p, file, start in sorted(errors, reverse=True)[:5]:
        print(f"File: {file} | Pause at: {start}s | Model p_eot: {p:.3f}")

if __name__ == "__main__":
    find_worst_errors()