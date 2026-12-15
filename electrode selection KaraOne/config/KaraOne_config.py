# -*- coding: utf-8 -*-
"""


Last modified 20261005
"""

from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Config:

    random_state=99
    num_subs=14   # Number of subjects
    sub_list=np.arange(1, num_subs+1) # List of subject IDs
    num_chs = 62
    sfreq = 256
    
    NF_freq_list= [60]
    BG_name_list=['Delta', 'Theta',  'Alpha','Beta', 'Gamma', 'Full']
    BG_list=[[0.5, 4], [4, 8],  [8, 13], [13, 30],  [30, 125], [0.5, 125]]
    
    timewin_name_list=['0_2000']
    timewin_list=[[0, 2.0]]
    
    prob_critera_ic=0.9  # ICLabel automatic rejection probability threshold
    # Artifact types to reject
    artifact_type=['muscle artifact','eye blink','heart beat','line noise',
                   'channel noise'] 
    
    event_id = {'/iy/'  : 0, '/uw/'  : 1, '/m/'  : 2, '/n/'  : 3, '/piy/' : 4, 
                '/tiy/' : 5, '/diy/' : 6, 'gnaw' : 7, 'knew' : 8, 'pat'   : 9,
                'pot'   : 10,}
