"""Compare validation-selected arms on the predeclared three archived runs."""
from field import *
if __name__=='__main__':
    n=sys.argv[1] if len(sys.argv)>1 else '2'
    selected=read(OUT/('selection'+n+'.json'))
    for item in selected['all']:
        assert sha(OUT/(item['variant']+'_best.pt'))==item['sha']
    report([item['variant']for item in selected['all']],'field'+n+'.json')
