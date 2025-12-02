# !/bin/python3

import imageio, os

PATH = '../Dst/mask'
for mask_num in range(1,5):
    filenames = [f for f in sorted(os.listdir(PATH)) if f.endswith(f"{mask_num}.png")]
    print(filenames)
    with imageio.get_writer(f'{PATH}/training{mask_num}.gif', mode='I',loop=0) as writer:
        for filename in filenames:
            image = imageio.imread(PATH+"/"+filename)
            writer.append_data(image)
        for _ in range(5):
            writer.append_data(image)
