def file_name(folder_n_l,basic_name_l,i_l):
    fname_l = './{t1}/{t1}_{t2}_{t3:03d}.txt'.format(t1=folder_n_l,t2=basic_name_l,t3=i_l)
    return fname_l


def message_beg():
    txt_l = '\t \t Stratigraphy from Subsidence Events'
    print(txt_l)
    print()

def read_input(inputfile):
    """
    Reading input data from strati_*.in
    """
    from numpy import append
    with open(inputfile) as f:
        lines = f.readlines()
        dummy =[]
        for line in lines:
            name_l = line.split()[0] 
            if name_l == 'model_id:':
                dummy.append(line.split()[-1])
            elif name_l in ('strati_len:','time_len:', 'cross_section_len:','numEQ:','num_mc:','num_proc:'):
                dummy.append(int(line.split()[-1]))
            else:
                dummy.append(float(line.split()[-1]))
    print(dummy)
    return dummy



