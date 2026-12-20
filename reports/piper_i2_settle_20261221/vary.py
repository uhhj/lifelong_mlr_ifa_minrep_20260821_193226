from full_run import *
if __name__=='__main__':
    sp=sys.argv[1];seed(77);audit()
    if not(D/('vary_'+sp+'.json')).exists():create(sp,True)
    for mode in sys.argv[2:]:
        m=Full(mode=='dual').eval()
        report_seq(sp,m,mode+'_vary',True)
        report_seq(sp,m,mode+'_regular',False)
        a,z=demo_scores(sp,m)
        save(mode+'_chrono_'+sp+'.json',a);log('natural',mode,a['changes'],a['unchanged'])
    log('PASS')
