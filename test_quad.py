"""Interactive replay using the same policy loader and KPIs as evaluation."""
from eval_quad import main

if __name__ == '__main__':
    import sys
    if '--render' not in sys.argv:
        sys.argv.append('--render')
    if '--slow' not in sys.argv:
        sys.argv.extend(['--slow', '0.02'])
    main()
