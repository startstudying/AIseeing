import sys
try:
    import mmaction
    print('mmaction version:', mmaction.__version__)
    print('OK')
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
