import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


import subprocess
import sys

if __name__ == '__main__':
    subprocess.run([
        sys.executable, '-m', 'streamlit', 'run',
        'app/streamlit_app.py',
        '--server.port', '8501'
    ])