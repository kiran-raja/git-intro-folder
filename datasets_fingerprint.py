import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import BatchSampler
from PIL import  Image
import numpy as np
import glob
import os
import cv2

def default_loader(path):
    try:
        img = np.array(Image.open(path).resize((256, 256)))
        #print(img.shape)
        #print("Test :: " + path)
        h, w = img.shape
        new_arr = np.zeros((h, w, 3))
        new_arr[:,:,0] = img
        new_arr[:,:,1] = img
        new_arr[:,:,2] = img
        img = new_arr.astype('uint8')
        #new_arr = np.array(new_arr)  # im2arr.shape: height x width x channel
        #img = (np.dstack((img,img,img)) * 255.999).astype(np.uint8)
        #img = Image.fromarray(img)
        #img_path = r'/Users/kiran/Documents/sandbox/scratch-pad/02463d258-vs-04201d193-mipgan-1.jpg'

        '''
        img = cv2.imread(path, 0)#cv2.COLOR_BGR2RGB)
        h, w = img[:,:,0].shape
        img = img.astype('uint8')
        #img = new_arr
        print(img.shape)
        '''
    except:
        with open('read_error.txt', 'a') as fid:
            fid.write(path+'\n')
        return Image.new('RGB', (224,224), 'white')
    return img

class RandomDataset(Dataset):
    def __init__(self, transform=None, dataloader=default_loader):
        self.transform = transform
        self.dataloader = dataloader

        with open('/home/pqzhuang/data/CUB/CUB_200_2011/val.txt', 'r') as fid:
            self.imglist = fid.readlines()

    def __getitem__(self, index):
        image_name, label = self.imglist[index].strip().split()
        image_path = image_name
        img = self.dataloader(image_path)
        img = self.transform(img)
        label = int(label)
        label = torch.LongTensor([label])

        return [img, label]


    def __len__(self):
        return len(self.imglist)

class RandomDatasetFromFolder(Dataset):
    def __init__(self, folder_path, transform=None, dataloader=default_loader):
        self.transform = transform
        self.dataloader = dataloader

        self.labels = []
        #folder_path = folder_path+'/*'
        #folder_paths = glob.glob(folder_path)
        self.train_data = []
        self.train_labels = []
        self.imglist = []
        class_label = 0
        for name in folder_path:
            files = glob.glob(name + "/*.bmp")
            for i, file in enumerate(files):
                #print(file)
                self.imglist.append(file)
                folder_name = os.path.basename(os.path.dirname(file))
                class_name = class_label#int(folder_name)-1
                #print(class_name)
                self.labels.append(class_name)
            class_label = class_label + 1

        self.labels = np.array(self.labels)
        #print(self.labels)
        self.labels = torch.LongTensor(self.labels)
        self.imglist = np.asarray(self.imglist)
        #print(self.imglist)

    def __getitem__(self, index):
        imagename = self.imglist[index]
        #print(imagename)
        image_path = imagename
        img = self.dataloader(image_path)
        img = self.transform(image=img)
        label = self.labels[index]
        label = int(label)
        label = torch.LongTensor([label])

        #img= torch.cat((img, img), 1)
        return (img, label, imagename)

    def __len__(self):
        return len(self.imglist)

class BatchDataset(Dataset):
    def __init__(self, transform=None, dataloader=default_loader):
        self.transform = transform
        self.dataloader = dataloader

        with open('/home/pqzhuang/data/CUB/CUB_200_2011/train.txt', 'r') as fid:
            self.imglist = fid.readlines()

        self.labels = []
        for line in self.imglist:
            image_path, label = line.strip().split()
            self.labels.append(int(label))
        self.labels = np.array(self.labels)
        self.labels = torch.LongTensor(self.labels)


    def __getitem__(self, index):
        image_name, label = self.imglist[index].strip().split()
        image_path = image_name
        img = self.dataloader(image_path)
        img = self.transform(img)
        label = int(label)
        label = torch.LongTensor([label])

        return [img, label]


    def __len__(self):
        return len(self.imglist)

class BatchCustomDatasetFromFolder(Dataset):
    def __init__(self, folder_path, transform=None, dataloader=default_loader):
        self.transform = transform
        self.dataloader = dataloader

        self.labels = []
        #folder_path = folder_path+'/*'
        #folder_paths = glob.glob(folder_path)
        self.train_data = []
        self.train_labels = []
        self.imglist = []
        class_label = 0
        for name in folder_path:
            #print(name)
            files = glob.glob(name + "/*.bmp")
            for i, file in enumerate(files):
                #print(file)
                self.imglist.append(file)
                folder_name = os.path.basename(os.path.dirname(file))
                class_name = class_label#int(folder_name)-1
                #print(class_name)
                self.labels.append(class_name)
            class_label = class_label + 1

        self.labels = torch.LongTensor(self.labels)

    def __getitem__(self, index):
        imagename = self.imglist[index]
        image_path = imagename
        img = self.dataloader(image_path)
        img = self.transform(image=img)
        label = self.labels[index]
        label = int(label)
        label = torch.LongTensor([label])


        #print(label)
        return (img, label)

    def __len__(self):
        return len(self.imglist)

class BalancedBatchSampler(BatchSampler):
    def __init__(self, dataset, n_classes, n_samples):
        self.labels = dataset.labels
        #print(self.labels)
        self.labels_set = list(set(self.labels.numpy()))
        self.label_to_indices = {label: np.where(self.labels.numpy() == label)[0]
                                 for label in self.labels_set}
        for l in self.labels_set:
            np.random.shuffle(self.label_to_indices[l])
        self.used_label_indices_count = {label: 0 for label in self.labels_set}
        self.count = 0
        self.n_classes = n_classes
        self.n_samples = n_samples
        self.dataset = dataset
        self.batch_size = self.n_samples * self.n_classes

    def __iter__(self):
        self.count = 0
        while self.count + self.batch_size < len(self.dataset):
            classes = np.random.choice(self.labels_set, self.n_classes, replace=False)
            indices = []
            for class_ in classes:
                indices.extend(self.label_to_indices[class_][
                               self.used_label_indices_count[class_]:self.used_label_indices_count[
                                                                         class_] + self.n_samples])
                self.used_label_indices_count[class_] += self.n_samples
                if self.used_label_indices_count[class_] + self.n_samples > len(self.label_to_indices[class_]):
                    np.random.shuffle(self.label_to_indices[class_])
                    self.used_label_indices_count[class_] = 0
            yield indices
            self.count += self.n_classes * self.n_samples

    def __len__(self):
        return len(self.dataset) // self.batch_size
