# Code adapted from https://github.com/SeulLee05/MOOD/blob/main/scorer/docking.py

import sys
import os
import numpy as np
from shutil import rmtree
from multiprocessing import Manager
from multiprocessing import Process
from multiprocessing import Queue
import subprocess
from openbabel import pybel

global dirname 
dirname = os.path.dirname(__file__)

class DockingVina(object):
    def __init__(self, target):
        super().__init__()
        
        if target == 'fa7':
            self.box_center = (10.131, 41.879, 32.097)
            self.box_size = (20.673, 20.198, 21.362)
        elif target == 'parp1':
            self.box_center = (26.413, 11.282, 27.238)
            self.box_size = (18.521, 17.479, 19.995)
        elif target == '5ht1b':
            self.box_center = (-26.602, 5.277, 17.898)
            self.box_size = (22.5, 22.5, 22.5)
        elif target == 'jak2':
            self.box_center = (114.758,65.496,11.345)
            self.box_size= (19.033,17.929,20.283)
        elif target == 'braf':
            self.box_center = (84.194,6.949,-7.081)
            self.box_size = (22.032,19.211,14.106)
        self.vina_program = os.path.join(dirname, 'qvina02')
        self.receptor_file = os.path.join(dirname, f'{target}.pdbqt')
        self.exhaustiveness = 8
        self.num_sub_proc = 10
        self.num_cpu_dock = 5
        self.num_modes = 10
        self.timeout_gen3d = 30
        self.timeout_dock = 100

        i = 0
        while True:
            tmp_dir = os.path.join(dirname, f'tmp/tmp{i}')
            if not os.path.exists(tmp_dir):
                #print(f'Docking tmp dir: {tmp_dir}')
                os.makedirs(tmp_dir)
                self.temp_dir = tmp_dir
                break
            i += 1

    def gen_3d(self, smi, ligand_mol_file):
        """
            generate initial 3d conformation from SMILES
            input :
                SMILES string
                ligand_mol_file (output file)
        """
        run_line = 'obabel -:%s --gen3D -O %s' % (smi, ligand_mol_file)
        result = subprocess.check_output(run_line.split(),
                                         stderr=subprocess.STDOUT,
                                         timeout=self.timeout_gen3d, universal_newlines=True)

    def docking(self, receptor_file, ligand_mol_file, ligand_pdbqt_file, docking_pdbqt_file):
        """
            run_docking program using subprocess
            input :
                receptor_file
                ligand_mol_file
                ligand_pdbqt_file
                docking_pdbqt_file
            output :
                affinity list for a input molecule
        """
        ms = list(pybel.readfile("mol", ligand_mol_file))
        m = ms[0]
        m.write("pdbqt", ligand_pdbqt_file, overwrite=True)
        run_line = '%s --receptor %s --ligand %s --out %s' % (self.vina_program,
                                                              receptor_file, ligand_pdbqt_file, docking_pdbqt_file)
        run_line += ' --center_x %s --center_y %s --center_z %s' %(self.box_center)
        run_line += ' --size_x %s --size_y %s --size_z %s' %(self.box_size)
        run_line += ' --cpu %d' % (self.num_cpu_dock)
        run_line += ' --num_modes %d' % (self.num_modes)
        run_line += ' --exhaustiveness %d ' % (self.exhaustiveness)
        result = subprocess.check_output(run_line.split(),
                                         stderr=subprocess.STDOUT,
                                         timeout=self.timeout_dock, universal_newlines=True)
        result_lines = result.split('\n')

        check_result = False
        affinity_list = list()
        for result_line in result_lines:
            if result_line.startswith('-----+'):
                check_result = True
                continue
            if not check_result:
                continue
            if result_line.startswith('Writing output'):
                break
            if result_line.startswith('Refine time'):
                break
            lis = result_line.strip().split()
            if not lis[0].isdigit():
                break
            affinity = float(lis[1])
            affinity_list += [affinity]
        return affinity_list

    def creator(self, q, data, num_sub_proc):
        """
            put data to queue
            input: queue
                data = [(idx1,smi1), (idx2,smi2), ...]
                num_sub_proc (for end signal)
        """
        for d in data:
            idx = d[0]
            dd = d[1]
            q.put((idx, dd))

        for i in range(0, num_sub_proc):
            q.put('DONE')

    def docking_subprocess(self, q, return_dict, sub_id=0):
        """
            generate subprocess for docking
            input
                q (queue)
                return_dict
                sub_id: subprocess index for temp file
        """
        while True:
            qqq = q.get()
            if qqq == 'DONE':
                break
            (idx, smi) = qqq
            # print(smi)
            receptor_file = self.receptor_file
            ligand_mol_file = '%s/ligand_%s.mol' % (self.temp_dir, sub_id)
            ligand_pdbqt_file = '%s/ligand_%s.pdbqt' % (self.temp_dir, sub_id)
            docking_pdbqt_file = '%s/dock_%s.pdbqt' % (self.temp_dir, sub_id)
            try:
                self.gen_3d(smi, ligand_mol_file)
            except Exception as e:
                print(e)
                print("gen_3d unexpected error:", sys.exc_info())
                print("smiles: ", smi)
                return_dict[idx] = 99.9
                continue
            try:
                affinity_list = self.docking(receptor_file, ligand_mol_file,
                                             ligand_pdbqt_file, docking_pdbqt_file)
            except Exception as e:
                print(e)
                print("docking unexpected error:", sys.exc_info())
                print("smiles: ", smi)
                return_dict[idx] = 99.9
                continue
            if len(affinity_list)==0:
                affinity_list.append(99.9)
            
            affinity = affinity_list[0]
            return_dict[idx] = affinity

    def predict(self, smiles_list):
        """
            input SMILES list
            output affinity list corresponding to the SMILES list
            if docking is fail, docking score is 99.9
        """
        data = list(enumerate(smiles_list))
        q1 = Queue()
        manager = Manager()
        return_dict = manager.dict()
        proc_master = Process(target=self.creator,
                              args=(q1, data, self.num_sub_proc))
        proc_master.start()

        procs = []
        for sub_id in range(0, self.num_sub_proc):
            proc = Process(target=self.docking_subprocess,
                           args=(q1, return_dict, sub_id))
            procs.append(proc)
            proc.start()

        q1.close()
        q1.join_thread()
        proc_master.join()
        for proc in procs:
            proc.join()
        keys = sorted(return_dict.keys())
        affinity_list = list()
        for key in keys:
            affinity = return_dict[key]
            affinity_list += [affinity]
        return affinity_list
    
    def __del__(self):
        if os.path.exists(self.temp_dir):
            rmtree(self.temp_dir)
            #print(f'{self.temp_dir} removed')


def reward_vina(smis, predictor, midpoint=8.0, temperature=1.5):
    reward = - np.array(predictor.predict(smis))
    reward = np.clip(reward, 0, None)
    #return reward
    return 1.0 / (1.0 + np.exp((midpoint-reward) / temperature))


if __name__ == '__main__':
    predictor = DockingVina('parp1')
    smis = [
        'C#CC(C)(C)NS(C)(=O)=O',
        'CC(C)(C=O)S(C)(=O)=O',
        'C#CCCN=C=S',
        'COCC(C)C=O',
        'COCC(C)C(C)N',
        'C[C@H](CCC(=O)N[C@@H]1CC[C@@H]2CCC[C@H]1O2)[C@H]1CC[C@H]2[C@@H]3[C@H](O)C[C@@H]4C[C@H](O)CC[C@]4(C)[C@H]3C[C@H](O)[C@]12C',
        'COC[C@H]1CCCN1C(=O)CC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3[C@H](O)C[C@@H]4C[C@H](OCOC5CCC5)CC[C@]4(C)[C@H]3C[C@H](Oc3ccc(CBr)nc3C)[C@]12C',
        'COC(=O)[C@@H]1CC[C@]1(C)C(=O)NC1C(C)(C)C(OC)C1(C)C',
        'CNC(=O)CCN(C)CCC(N)=O',
        'C=C(CCl)O[C@@H]1C[C@@H]2C[C@H](O)CC[C@]2(C)[C@H]2C[C@H](O)[C@]3(C)[C@@H]([C@H](C)CCC(=O)N(CC45CC(CO4)C5)C(CC)CO)CC[C@H]3[C@H]12',
        'CNC(=O)C1CCCN1C(=O)CNC(=O)C1(NC(=O)NC(=O)N(Cc2ccc(Nc3cc(C(F)(F)F)ccn3)cc2)C(=O)C(=O)NC(CN2CCN(C)CC2)c2ccccc2)CCCCC1',
        'CN(C(=O)C1CCCN1)C(=O)N(c1ccc(CNC(=O)N(C(=O)C(N)=O)c2nc(C3CC3)cs2)cc1)c1cc(C(F)(F)F)ccn1',
        'CC1(C)CCC(CNc2cc(C#N)cnn2)NC1',
        'C=CCOc1cncc(-c2cc(C=C(C)CCC(=O)OC)cc3[nH]c(=O)oc23)c1'
    ]
    print(reward_vina(smis, predictor))