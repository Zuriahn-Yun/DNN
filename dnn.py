import numpy as np
from numpy import random
import argparse
import sys

def parse_arguments():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('-train_feat', type=str, required=True,
                        help='Training set feature file')
    parser.add_argument('-train_target', type=str, required=True,
                        help='Training set target file')
    parser.add_argument('-dev_feat', type=str, required=True,
                        help='Development set feature file')
    parser.add_argument('-dev_target', type=str, required=True,
                        help='Development set target file')
    parser.add_argument('-nunits', type=int, required=True,
                        help='Number of hidden units per layer')
    parser.add_argument('-nlayers', type=int, required=True,
                        help='Number of hidden layers')
    parser.add_argument('-hidden_act', type=str, required=True, choices=['sig', 'tanh', 'relu'],
                         help='Hidden unit activation function')
    parser.add_argument('-type', type=str, required=True, choices=['C', 'R'],
                        help='Problem mode: C for classification, R for regression')
    parser.add_argument('-output_dim', type=int, required=True,
                        help='Number of classes or output dimension')
    parser.add_argument('-total_updates', type=int, required=True,
                        help='Total number of updates (gradient steps)')
    parser.add_argument('-learnrate', type=float, required=True,
                        help='Learning rate')
    parser.add_argument('-init_range', type=float, required=True,
                        help='Range for uniform random initialization')
    parser.add_argument('-mb', type=int, required=True,
                        help='Minibatch size (0 for full batch)')
    parser.add_argument('-report_freq', type=int, required=True,
                        help='Frequency of reporting performance')
    parser.add_argument('-v', action='store_true',
                        help='Verbose mode')
    
    return parser.parse_args() 

 
class Dataset:
      
    def __init__(self,featureFilename,targetFilename):
        
        self.featureFilename = featureFilename
        
        self.targetFilename = targetFilename
        
        
        # This List will hold feature Data
        self.featureDataset = []
        
        # This list will hold Target Data
        self.targetDataset = []
        
        try:
            with open(self.featureFilename,"r") as file:
                
                line = file.readline()
                
                while line:
                    
                    curr = []
                    
                    for value in line.split():
                        curr.append(float(value))   
                    
                    self.featureDataset.append(curr)
                    
                    line = file.readline()
    
                self.featureDataset = np.array(self.featureDataset)
                
            with open(self.targetFilename,"r") as file2:
                
                line = file2.readline()
                
                while line:
                    
                    curr = []
                    
                    for value in line.split():
                        curr.append(float(value))   
                    
                    self.targetDataset.append(curr)
                    
                    line = file2.readline()
    
                self.targetDataset = np.array(self.targetDataset)
                
        except:
            
            print("File: " + self.targetDataset + " Could not be Opened")
        
        
       
class Dataloader:
   
    def __init__(self,featureDataset,MiniBatch_Size,targetDataset):

        self.featureDataset = featureDataset
        
        self.targetDataset = targetDataset
        
        self.miniBatchSize = MiniBatch_Size
        
                
    def getNumFeatures(self):
        
        return self.featureDataset.shape[1]

    # Returns a list of minibatches for the epoch
    def MakeMinibatch(self):
 
        # If minibatches is set to 0 our minibatch is the entire dataset
        if self.miniBatchSize == 0:
            
            featureMiniBatches = np.array([self.featureDataset])
            
            targetMiniBatches = np.array([self.targetDataset])
            
            return featureMiniBatches,targetMiniBatches

        else:
            
            featureMiniBatches = []
            targetMiniBatches = []
            
            # Splice 
            for i in range(int(((self.featureDataset.shape[0] - (self.featureDataset.shape[0] % self.miniBatchSize)))/self.miniBatchSize)): 
                    
                    featureMiniBatch = self.featureDataset[i * self.miniBatchSize : i * self.miniBatchSize + self.miniBatchSize:,]
                    targetMiniBatch = self.targetDataset[i * self.miniBatchSize : i * self.miniBatchSize + self.miniBatchSize:,]
                    
                    featureMiniBatches.append(featureMiniBatch)
                    targetMiniBatches.append(targetMiniBatch)
                    
            featureMiniBatches = np.array(featureMiniBatches)
            targetMiniBatches = np.array(targetMiniBatches)
                        
            return featureMiniBatches,targetMiniBatches
     

class Runner:
    def __init__(self):
        args = parse_arguments()
        # Initialize Command Line Arguments
        self.train_features_filename = args.train_feat
        self.train_target_filename = args.train_target
        self.dev_feat_fn = args.dev_feat
        self.dev_target_fn = args.dev_target
        self.hidden_unit_activation = args.hidden_act       
        self.num_layers = args.nlayers
        self.hidden_units = args.nunits
        self.minibatchSize = args.mb
        # Counting the number of Epochs ran
        self.epoch = 0
        # Updates Completed
        self.updates = 0
        # Total Updates we will run 
        self.total_updates = args.total_updates
        self.learn_rate = args.learnrate
        self.report_freq = args.report_freq
        self.output_dim = args.output_dim
        self.type = args.type
        
        if(args.v):
            self.verbose_mode = True
        else:
            self.verbose_mode = False
        
        self.weightRange = args.init_range
         
        # Load Data
        DatasetObject =  Dataset(self.train_features_filename,self.train_target_filename)
        
        devSetObject = Dataset(self.dev_feat_fn,self.dev_target_fn)
        
        self.featureDev = np.array(devSetObject.featureDataset)
        
        self.targetDev = np.array(devSetObject.targetDataset)
        
        self.featureDataset = DatasetObject.featureDataset
        
        self.targetDataset = DatasetObject.targetDataset

        self.dataloader = Dataloader(self.featureDataset,self.minibatchSize,self.targetDataset)
        
        # Number of Features
        self.D = self.dataloader.getNumFeatures()
        
        # Number of Data Points
        self.N = self.featureDataset.shape[0]
        
        
    def getMiniBatch(self):
        
        #each epoch, we need a new over-arching seed
        seed = random.randint(0, 2**16)
        np.random.seed(seed)
        
        
        # Shuffle dataset and initialize minibatches
        np.random.shuffle(self.featureDataset)
        np.random.seed(seed)
        np.random.shuffle(self.targetDataset)
        
        return self.dataloader.MakeMinibatch()
    
class Model:
    def __init__(self,runner):
        # Runnner   
        self.runner = runner
        
        # Learning Rate
        self.learnrate = self.runner.learn_rate
        
        # Weight Range
        self.weightRange = self.runner.weightRange
        
        # Activation Function
        self.activation = self.runner.hidden_unit_activation
        
        # Minibatch Size
        self.miniBatchSize = self.runner.minibatchSize
        
        # Number of Layers 
        self.numLayers = self.runner.num_layers
        
        # Hidden Units
        self.L = self.runner.hidden_units
        
        # Data Points
        if self.runner.minibatchSize == 0:
            self.N = self.runner.N
            # Set Minibatch Size to N
            self.runner.minibatchSize = self.runner.N
            self.miniBatchSize = self.runner.N
            
        else:
            self.N = self.runner.minibatchSize
            
        # Ouput Vector Size
        self.C = self.runner.output_dim
        
        # Number of Features
        self.D = self.runner.D
        
        # Regression or Classification 
        self.type = self.runner.type
        
        # This is a list containing all of our hidden layers and our final layer
        self.listHiddenLayer = []
        
        firstlayer = layers(self.L,self.activation,self.D)
        
        # Creating First layer
        # Weight matrix = D x L
        firstlayer.weights = np.random.uniform(-1 * self.weightRange,self.weightRange,(self.D,self.L))
      
        # Bias = L x 1
        firstlayer.bias = np.random.uniform(-1 * self.weightRange,self.weightRange,(self.L,1))
        
        self.listHiddenLayer.append(firstlayer)
        
        for i in range(0,self.numLayers):
            
            hiddenlayer = layers(self.L,self.activation,self.D)
                
            # Middle layers
            # Weight matrix = L x L
            hiddenlayer.weights = np.random.uniform(-1 * self.weightRange,self.weightRange,(self.L,self.L))
                
            # Bias = L x 1
            hiddenlayer.bias = np.random.uniform(-1 * self.weightRange,self.weightRange,(self.L,1))
            
            self.listHiddenLayer.append(hiddenlayer)

        finallayer = layers(self.L,self.activation,self.D)
        
        # Weight matrix = L x C
        finallayer.weights = np.empty([self.L,self.C])
        finallayer.weights  = np.random.uniform(-1 * self.weightRange,self.weightRange,(self.L,self.C))
                
        # Bias = C x 1
        finallayer.bias = np.empty([self.C,self.N])
        finallayer.bias = np.random.uniform(-1 * self.weightRange,self.weightRange,(self.C,1))
        
        self.listHiddenLayer.append(finallayer)
        
        
    # Data is a single Minibatch
    # Right now, requires that input is transposed
    def devForwardPass(self,data):
        
        for i in range(len(self.listHiddenLayer)-1):
            
            currentLayer = self.listHiddenLayer[i]
            
            z = currentLayer.computeZ(data)
            
            a = currentLayer.computeA(z)
            
            data = a
            
        last_layer = self.listHiddenLayer[-1]
       
        z = np.array(last_layer.computeZ(data)).T
        
        if self.type == "C":
            # Do softmax on each row
            for i in range(0,z.shape[0]):
                curr = np.e**z[i]
                z[i]= curr/np.sum(curr)
            return z
        else:
            return z

    
    def trainingForwardPass(self,data):
        
        return self.devForwardPass(data)
    
    def backPass(self,input,output,target):
        
        targetMatrix = []
        
        # Calculate the target matrix
        if self.type == "C":
            # Classification
            for row in target:
                value = int(row[0])
                if self.C > 2:
                    value = value - 1 
                targetOneHot = np.zeros(self.C)
                targetOneHot[value] = 1.0
                
                targetMatrix.append(targetOneHot.tolist())
        
        else:
            # Regression
            targetMatrix = target
      
        
        # targetMatrix = np.array(targetMatrix)  
       
        # Calculating the final layers signal
        sigL = np.array(output - targetMatrix)
        
        lastlayer = self.listHiddenLayer[-1]
    
        lastlayer.signal = sigL.T
        
        prevSignal = lastlayer.signal
        prevWeight = lastlayer.weights
       
        for i in range(len(self.listHiddenLayer) - 2, -1, -1): 
    
            curr = self.listHiddenLayer[i]
            
            derivativeZ = 0
            
            if self.activation == "relu":
                derivativeZ = self.reluDerivative(curr)
            if self.activation == "sig":
                derivativeZ = self.logSigmoidDerivative(curr)
            if self.activation == "tanh":
                derivativeZ = self.tanhDerivative(curr)
    
            # Derivative of the current activation
            curr.signal = np.array(derivativeZ * np.matmul(prevWeight,prevSignal))

            curr.dBias = np.array((1/self.N) * np.matmul(np.ones(self.N),curr.signal.T))
            
            prevWeight = curr.weights
            prevSignal = curr.signal
            
            # Updated Bias 
            curr.bias = (curr.bias.T - (self.learnrate * curr.dBias)).T
            
            if i == 0:
                prevActivation = np.array(input)
                
            else:
                previousLayer = self.listHiddenLayer[i - 1]
                prevActivation = previousLayer.a
            
            curr.dWeight = np.array((1/self.N) * np.matmul(prevActivation,curr.signal.T))
            
            # Updating Weights
            curr.weights = curr.weights - (self.learnrate * curr.dWeight)
           
            
        # One update is done, incrementing updates
        self.runner.updates +=1
                    
    # Common Activation Function Derivative Functions
    def logSigmoidDerivative(self,layer):
        return (1/(1 + np.exp(-1 * layer.z))) * (1-(1/(1 + np.exp(-1 * layer.z))))
        
    def tanhDerivative(self,layer):
        return 1 - (np.tanh(layer.z) * np.tanh(layer.z))
    
    def reluDerivative(self,layer):
        return (layer.z > 0).astype(float)
    
    def performance(self,output,target):
        if self.type == "C":
            true = 0
            false = 0
            for m in range(len(output)):
                prediction = np.argmax(output[m])
                if prediction == int(target[m][0]):
                    true +=1
                else:
                    false +=1
            accuracy = true/(true + false)
            #round it to three decimal places
            rounded_accuracy = f"{accuracy:.3f}"
            return rounded_accuracy
            
        elif self.type == "R":
        
            # Regression
            loss = np.mean((np.square(target - output)))
            
            rounded_loss= f"{loss:.3f}"
            return rounded_loss
        else:
            print("Not valid type")
            return -1

class layers:
    def __init__(self,HiddenUnits,ActivationFunction,Features):
        # Loss with respect to Bias
        self.dBias = None
        # Loss with Respect to Weight
        self.dWeight = None
        
        # Error Signals
        self.signal = None

        # Number of Hidden Units
        self.HiddenUnits = HiddenUnits

        # Size of Biases Vector
        self.bias = None
        
        # Size of Weights Matrix
        self.weights = None
        
        # Activation Function
        self.activationFunction = ActivationFunction
        
        # Initializing z and a for each layer
        self.z = np.array([])
        self.a = np.array([])

    # Computing Z 
    def computeZ(self,inputVector):
        self.z = np.array(np.matmul(self.weights.T,inputVector) + self.bias)
        return self.z

    # Computing A
    def computeA(self,forwardoutput):
        
        # Run activation on array and return 
        if (self.activationFunction == "relu"):
            self.a = np.maximum(0,self.z)
            
        elif(self.activationFunction == "tanh"):
            self.a = np.tanh(self.z)
            
        elif(self.activationFunction == "sig"):
            self.a = (1/(1 + np.exp(-1 * self.z)))
            
        else:
            print("Error: not acceptable input")
        return self.a
    
def main():
    
    runner = Runner()
   
    model = Model(runner)
    
    devfeature = runner.featureDev
    devtarget = runner.targetDev
    
    while runner.updates != runner.total_updates:
        
        # Creating the first set of Batches 
        if runner.updates == 0:
            featureMinibatches,targetMiniBatches = runner.getMiniBatch()
            
        # Creating new data for each epoch
        
        elif ((runner.updates % (runner.N // runner.minibatchSize)) == 0) and (runner.updates != 0):
            featureMinibatches, targetMiniBatches = runner.getMiniBatch()
            # If we are here we are creating new data, meaning we have completed an epoch so we can add 1
            runner.epoch = runner.epoch +  1
        for b in range(len(featureMinibatches)):
            
            output = np.array(model.trainingForwardPass(featureMinibatches[b].T))
    
            target = targetMiniBatches[b]
    
            model.backPass(featureMinibatches[b].T,output,target)
            
            if runner.updates % runner.report_freq == 0:
                
                if(runner.verbose_mode == True):
               
                    minibatchPerformance = model.performance(output,target)
            
                    devOutput = model.devForwardPass(devfeature.T)
            
                    devPerformance = model.performance(devOutput,devtarget)
                    
                    print("Epoch ", str(runner.epoch).zfill(4), " UPDATE ", str(runner.updates).zfill(6),":"," minibatch=", minibatchPerformance, " dev=", devPerformance,sep = "")
                else:
                    devOutput = model.devForwardPass(devfeature.T)
                    devPerformance = model.performance(devOutput,devtarget)
                    print("Epoch ", str(runner.epoch).zfill(4), " UPDATE ", str(runner.updates).zfill(6),":", " dev=", devPerformance,sep = "")

            if runner.updates == runner.total_updates:
                break
          
if __name__ == "__main__":
    
    # Simulate Command Line Args
    sys.argv = [
        
        "prog1.py",                                         
        '-train_feat'   , "prog1\prog1_data\dataset10.train_features.txt",     
        '-train_target' , "prog1\prog1_data\dataset10.train_targets.txt",                 
        '-dev_feat'     , "prog1\prog1_data\dataset10.dev_features.txt",                 
        '-dev_target'   , "prog1\prog1_data\dataset10.dev_targets.txt",                 
        '-nunits'       , "32",                                                
        '-nlayers'      , "8",                                            
        '-hidden_act'   , "relu",                                         
        '-type'         , "C",                                          
        '-output_dim'   , "2",                                            
        '-total_updates', "1000",                                           
        '-learnrate'     , ".01",                                        
        '-init_range'   , ".001",                                           
        '-mb'           , "100",                                   
        '-report_freq'  , "1", 
        '-v'                                                                                             
    ]
    
    main()
