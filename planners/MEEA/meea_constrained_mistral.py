import pickle
from multiprocessing import Process
import multiprocessing
if __name__ == "__main__":
    multiprocessing.set_start_method('spawn')
import torch
import numpy as np
from valueEnsemble import ValueEnsemble
import signal
from contextlib import contextmanager
from policyNet import MLPModel
import os
from rdkit import Chem
from rdkit.Chem import AllChem
import pandas as pd
class TimeoutException(Exception): pass
from argparse import ArgumentParser
from dotenv import load_dotenv
from larc.system.mistral import System


@contextmanager
def time_limit(seconds):
    def signal_handler(signum, frame):
        raise TimeoutException
    signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def prepare_starting_molecules():
    starting_mols = set(list(pd.read_csv('./prepare_data/origin_dict.csv')['mol']))
    return starting_mols

def smiles_to_fp(s, fp_dim=2048, pack=False):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        print("Invalid SMILES: ", s)
        mol = Chem.MolFromSmiles("")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=fp_dim)
    onbits = list(fp.GetOnBits())
    arr = np.zeros(fp.GetNumBits(), dtype=bool)
    arr[onbits] = 1
    if pack:
        arr = np.packbits(arr)
    return arr


def batch_smiles_to_fp(s_list, fp_dim=2048):
    fps = []
    for s in s_list:
        fps.append(smiles_to_fp(s, fp_dim))
    fps = np.array(fps)
    assert fps.shape[0] == len(s_list) and fps.shape[1] == fp_dim
    return fps


class MinMaxStats(object):
    def __init__(self, min_value_bound=None, max_value_bound=None):
        self.maximum = min_value_bound if min_value_bound else -float('inf')
        self.minimum = max_value_bound if max_value_bound else float('inf')

    def update(self, value):
        self.maximum = max(self.maximum, value)
        self.minimum = min(self.minimum, value)

    def normalize(self, value) -> float:
        if self.maximum > self.minimum:
            return (np.array(value) - self.minimum) / (self.maximum - self.minimum)
        return value


class Node:
    def __init__(self, state, h, prior, cost=0, action_mol=None, fmove=0, reaction=None, template=None, parent=None, cpuct=1.5):
        self.state = state
        self.cost = cost
        self.h = h
        self.prior = prior
        self.visited_time = 0
        self.is_expanded = False
        self.template = template
        self.action_mol = action_mol
        self.fmove = fmove
        self.reaction = reaction
        self.parent = parent
        self.cpuct = cpuct
        self.ancestor_criteria_cache = None
        self.children = []
        self.child_illegal = np.array([])
        if parent is not None:
            self.g = self.parent.g + cost
            self.parent.children.append(self)
            self.depth = self.parent.depth + 1
        else:
            self.g = 0
            self.depth = 0
        self.f = self.g + self.h
        self.f_mean_path = []

    def child_N(self):
        N = [child.visited_time for child in self.children]
        return np.array(N)

    def child_p(self):
        prior = [child.prior for child in self.children]
        return np.array(prior)

    def child_U(self):
        child_Ns = self.child_N() + 1
        prior = self.child_p()
        child_Us = self.cpuct * np.sqrt(self.visited_time) * prior / child_Ns
        return child_Us

    def child_Q(self, min_max_stats):
        child_Qs = []
        for child in self.children:
            if len(child.f_mean_path) == 0:
                child_Qs.append(0.0)
            else:
                child_Qs.append(1 - np.mean(min_max_stats.normalize(child.f_mean_path)))
        return np.array(child_Qs)

    def select_child(self, min_max_stats, system=None):
        action_score = self.child_Q(min_max_stats) + self.child_U() - self.child_illegal
        print("MCTS Pre-Constraint Action Scores: ", action_score)
        if system is not None:
            for i, child in enumerate(self.children):
                if child.reaction is not None:
                    action_score[i] += system[child.reaction]
        print("MCTS Constraint-Adjusted Action Scores: ", action_score)
        best_move = np.argmax(action_score)
        return best_move
    
    def ancestor_criteria(self, system : System, force_compute=True):
        if self.ancestor_criteria_cache is not None:
            return self.ancestor_criteria_cache
        elif self.parent is not None:
            criteria_score = self.parent.ancestor_criteria(system, force_compute=force_compute)
            if self.reaction is not None:
                if force_compute:
                    criteria_score += system.do_eval(self.reaction)
                    self.ancestor_criteria_cache = criteria_score
                else:
                    criteria_score += system[self.reaction]
            return criteria_score
        else:
            return 0.0


def prepare_value(model_f, gpu=None):
    if gpu == -1:
        device = 'cpu'
    else:
        device = 'cuda:' + str(gpu)
    model = ValueEnsemble(2048, 128, 0.1).to(device)
    model.load_state_dict(torch.load(model_f, map_location=device))
    model.eval()
    return model

def prepare_expand(model_path, gpu=-1):
    if gpu == -1:
        device = 'cpu'
    else:
        device = 'cuda:' + str(gpu)
    one_step = MLPModel(model_path, './saved_model/template_rules.dat', device=device)
    return one_step



def value_fn(model, mols, device):
    num_mols = len(mols)
    fps = batch_smiles_to_fp(mols, fp_dim=2048).reshape(num_mols, -1)
    index = len(fps)
    if len(fps) <= 5:
        mask = np.ones(5)
        mask[index:] = 0
        fps_input = np.zeros((5, 2048))
        fps_input[:index, :] = fps
    else:
        mask = np.ones(len(fps))
        fps_input = fps
    fps = torch.FloatTensor([fps_input.astype(np.float32)]).to(device)
    mask = torch.FloatTensor([mask.astype(np.float32)]).to(device)
    v = model(fps, mask).cpu().data.numpy()
    return v[0][0]

class MCTS_A:
    def __init__(self, target_mol, known_mols, value_model, expand_fn, device, simulations, cpuct, constraint_system):
        self.target_mol = target_mol
        self.known_mols = known_mols
        self.expand_fn = expand_fn
        self.value_model = value_model
        self.constraint_system = constraint_system
        self.device = device
        self.cpuct = cpuct
        root_value = value_fn(self.value_model, [target_mol], self.device)
        self.root = Node([target_mol], root_value, prior=1.0, cpuct=self.cpuct)
        self.open = [self.root]
        self.visited_policy = {}
        self.visited_state = []
        self.min_max_stats = MinMaxStats()
        self.min_max_stats.update(self.root.f)
        self.opening_size = simulations
        self.iterations = 0

    def select_a_leaf(self):
        # print(tracemalloc.get_traced_memory())
        current = self.root
        while True:
            current.visited_time += 1
            if not current.is_expanded:
                return current
            best_move = current.select_child(self.min_max_stats, self.constraint_system)
            current = current.children[best_move]

    def select(self):
        openings = [self.select_a_leaf() for _ in range(self.opening_size)]
        stats = [opening.f for opening in openings]
        stats = [float(s) for s in stats] # ensure all floats for argmin
        print("pre-minmax stats: ", stats)
        if max(stats) == min(stats):
            stats = [1.0 for s in stats]
        else:
            stats = [(float(s) - min(stats)) / (max(stats) - min(stats)) for s in stats] # normalize to [0, 1]
        # assert([opening.ancestor_criteria_cache is not None for opening in openings]) # uncomment for debugging
        print("pre-constraint scores: ", stats)
        const = [float(opening.ancestor_criteria(self.constraint_system, True)) for opening in openings]
        print("constraint scores: ", const)
        stats = [float(s - const) for s, const in zip(stats, const)]
        print("post-constraint scores: ", stats)
        index = np.argmin(stats)
        return openings[index]

    def expand(self, node):
        node.is_expanded = True
        expanded_mol_index = 0
        expanded_mol = node.state[expanded_mol_index]
        if expanded_mol in self.visited_policy.keys():
            expanded_policy = self.visited_policy[expanded_mol]
        else:
            expanded_policy = self.expand_fn.run(expanded_mol, topk=50)
            self.iterations += 1
            if expanded_policy is not None and (len(expanded_policy['scores']) > 0):
                self.visited_policy[expanded_mol] = expanded_policy.copy()
            else:
                self.visited_policy[expanded_mol] = None
        if expanded_policy is not None and (len(expanded_policy['scores']) > 0):
            node.child_illegal = np.array([0] * len(expanded_policy['scores']))
            for i in range(len(expanded_policy['scores'])):
                reactant = [r for r in expanded_policy['reactants'][i].split('.') if r not in self.known_mols]
                reactant = reactant + node.state[: expanded_mol_index] + node.state[expanded_mol_index + 1:]
                reactant = sorted(list(set(reactant)))
                cost = - np.log(np.clip(expanded_policy['scores'][i], 1e-3, 1.0))
                template = expanded_policy['template'][i]
                reaction = expanded_policy['reactants'][i] + '>>' + expanded_mol
                priors = np.array([1.0 / len(expanded_policy['scores'])] * len(expanded_policy['scores']))
                if len(reactant) == 0:
                    print("DEBUGGING>>> No reactant.")
                    child = Node([], 0, cost=cost, prior=priors[i], action_mol=expanded_mol, reaction=reaction, fmove=len(node.children), template=template, parent=node, cpuct=self.cpuct)
                    child.ancestor_criteria(self.constraint_system, force_compute=True)
                    return True, child
                else:
                    print("DEBUGGING>>> %d reactants." % len(reactant))
                    h = value_fn(self.value_model, reactant, self.device)
                    child = Node(reactant, h, cost=cost, prior=priors[i], action_mol=expanded_mol, reaction=reaction, fmove=len(node.children), template=template, parent=node, cpuct=self.cpuct)
                    if '.'.join(reactant) in self.visited_state:
                        node.child_illegal[child.fmove] = 1000
                        back_check_node = node
                        while back_check_node.parent != None and np.all(back_check_node.child_illegal > 0):
                            back_check_node.parent.child_illegal[back_check_node.fmove] = 1000
                            back_check_node = back_check_node.parent
        else:
            if node is not None and node.parent is not None:
                node.parent.child_illegal[node.fmove] = 1000
                back_check_node = node.parent
                while back_check_node != None and back_check_node.parent != None and np.all(back_check_node.child_illegal > 0):
                    back_check_node.parent.child_illegal[back_check_node.fmove] = 1000
                    back_check_node = back_check_node.parent
        return False, None

    def update(self, node):
        stat = node.f
        self.min_max_stats.update(stat)
        current = node
        while current is not None:
            current.f_mean_path.append(stat)
            current = current.parent

    def search(self, times):
        success, node = False, None
        while self.iterations < times and not success and (not np.all(self.root.child_illegal > 0) or len(self.root.child_illegal) == 0):
            expand_node = self.select()
            print("DEBUGGING>>> Selected node: ", expand_node.state)
            if '.'.join(expand_node.state) in self.visited_state:
                print("DEBUGGING>>> Already visited.")
                expand_node.parent.child_illegal[expand_node.fmove] = 1000
                back_check_node = expand_node.parent
                while back_check_node != None and back_check_node.parent != None and np.all(back_check_node.child_illegal > 0):
                    back_check_node.parent.child_illegal[back_check_node.fmove] = 1000
                    back_check_node = back_check_node.parent
                continue
            else:
                self.visited_state.append('.'.join(expand_node.state))
                success, node = self.expand(expand_node)
                self.update(expand_node)
            if self.visited_policy[self.target_mol] is None:
                print("DEBUGGING>>> No visited policy for target molecule.")
                return False, None, times
            else:
                print("DEBUGGING>>> Visited policy for target molecule: ", self.visited_policy[self.target_mol])
        return success, node, self.iterations

    def vis_synthetic_path(self, node):
        if node is None:
            return [], []
        reaction_path = []
        template_path = []
        current = node
        while current is not None:
            reaction_path.append(current.reaction)
            template_path.append(current.template)
            current = current.parent
        return reaction_path[::-1], template_path[::-1]


def play(dataset, mols, thread, known_mols, value_model, expand_fn, device, simulations, cpuct, times, system):
    routes = []
    templates = []
    successes = []
    depths = []
    counts = []
    i = 0
    for mol in mols:
        i += 1
        player = MCTS_A(mol, known_mols, value_model, expand_fn, device, simulations, cpuct, system)
        final_error = None
        try:
            # with time_limit(600):
            success, node, count = player.search(times)
            route, template = player.vis_synthetic_path(node)
        except Exception as e:
            print("DEBUGGING>>> Error during search", str(e))
            final_error = e
            success = False
            route = [None]
            template = [None]
        routes.append(route)
        templates.append(template)
        successes.append(success)
        save_dir = system.save_dir
        with open(f"{save_dir}/player_graph_th{thread:02d}_idx{i:04d}.pkl", "wb") as f:
            pickle.dump(player.root, f)
        if success:
            depths.append(node.depth)
            counts.append(count)
        else:
            depths.append(32)
            counts.append(-1)
            try:
                print("DEBUGGING>>> Failed to find a synthetic route after %d iterations." % (player.iterations))
            except:
                print("DEBUGGING>>> Failed to find a synthetic route")
        if final_error is not None:
            raise final_error
    ans = {
        'route': routes,
        'template': templates,
        'success': successes,
        'depth': depths,
        'counts': counts
    }
    with open(save_dir+'/stat_norm_retro_' + dataset + '_' + str(simulations) + '_' + str(cpuct) + '_' + str(thread) + '.pkl', 'wb') as writer:
        pickle.dump(ans, writer, protocol=4)
    return ans


def gather(dataset, simulations, cpuct, times, system):
    result = {
        'route': [],
        'template': [],
        'success': [],
        'depth': [],
        'counts': []
    }
    for i in range(1):
        file = system.save_dir+'/stat_norm_retro_' + dataset + '_' + str(simulations) + '_' + str(cpuct) + '_' + str(i) + '.pkl'
        with open(file, 'rb') as f:
            data = pickle.load(f)
        for key in result.keys():
            result[key] += data[key]
        os.remove(file)
    success = np.mean(result['success'])
    depth = np.mean(result['depth'])
    fr = open('result_simulation.txt', 'a')
    fr.write(dataset + '\t' + str(simulations) + '\t' + str(times) + '\t' + str(cpuct) + '\t' + str(success) + '\t' + str(depth) + '\n')
    f = open(system.save_dir+'/stat_pc_' + dataset + '_' + str(simulations) + '_' + str(cpuct) + '.pkl', 'wb')
    pickle.dump(result, f)
    f.close()

from larc.tools import Carcinogenicity, Pyrophoricity, Similarity, AIExpert, Answer

def main(args):
    os.makedirs(args.save_dir, exist_ok=True)
    system = System(args.prompt, tools={
        "Carcinogenicity": Carcinogenicity(),
        "Pyrophoricity": Pyrophoricity(),
        "Similarity": Similarity(),
        "AIExpert": AIExpert(),
        "Answer": Answer()
    }, save_dir=args.save_dir, overall_weight=args.weight)
    known_mols = prepare_starting_molecules()
    simulations = args.simulations
    cpuct = 4.0
    one_steps = []
    devices = []
    value_models = []
    gpus = [0] #, 0, 0, 0, 0, 0, 0] #, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3]
    model_path = './saved_model/policy_model.ckpt'
    model_f = './saved_model/value_pc.pt'
    for i in range(len(gpus)):
        one_step = prepare_expand(model_path, gpus[i])
        device = torch.device('cuda:' + str(gpus[i]))
        value_model = prepare_value(model_f, gpus[i])
        value_models.append(value_model)
        one_steps.append(one_step)
        devices.append(device)
    intervals = 1
    num_more = 0
    data = "manual"
    targets = [system.product]
    times = 500
    i = 0
    return play(data, targets, i, known_mols, value_models[i], one_steps[i], devices[i], simulations, cpuct, times, system)
    # gather(data, simulations, cpuct, times, system)

if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--name", "-n", type=str, help="Name of the experiment", default="manual")
    ap.add_argument("--weight", "-w", type=float, help="Overall weight of the constraints", default=2.0)
    ap.add_argument("--save_dir", "-s", type=str, help="Directory to save the results", default="./test")
    ap.add_argument("--simulations", "-k", type=int, help="Number of simulations (K_MCTS from MEEA*)", default=5)
    ap.add_argument("prompt", type=str, help="instructions of the experiment, including the target molecule and constraints")
    args = ap.parse_args()
    main(args)