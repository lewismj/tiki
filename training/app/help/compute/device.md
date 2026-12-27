## Configure compute

What the next run trains on. The first GPU is what the trainer chooses by itself.

On Windows training is a Windows program, with all of the machine's memory. The other jobs run in WSL, and the memory shown is WSL's, which is less: `memory=` in the `.wslconfig` file of your home folder sets it.
