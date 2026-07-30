import json
import io
import sys
import os

print("--- Running src/sms1.ipynb ---")

# Change directory to src so relative paths inside the notebook resolve correctly
os.chdir(os.path.join(os.path.dirname(__file__), 'src'))

with open('sms1.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

glob = {}
exec_count = 1

for idx, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        print(f"\n[Cell {idx+1}] Executing code cell...")
        
        old_stdout = sys.stdout
        redirected_output = io.StringIO()
        sys.stdout = redirected_output
        
        try:
            exec(source, glob)
            output_text = redirected_output.getvalue()
            sys.stdout = old_stdout
            print(output_text)
            
            cell['execution_count'] = exec_count
            outputs = []
            if output_text:
                outputs.append({
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [line + "\n" for line in output_text.splitlines()]
                })
            cell['outputs'] = outputs
            exec_count += 1
        except Exception as e:
            sys.stdout = old_stdout
            print(f"Error in Cell {idx+1}: {e}")
            cell['outputs'] = [{
                "output_type": "error",
                "ename": type(e).__name__,
                "evalue": str(e),
                "traceback": [str(e)]
            }]
            break

with open('sms1.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("\n--- Completed execution of src/sms1.ipynb ---")
