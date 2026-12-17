import subprocess
from pathlib import Path

import hydra
import requests

from utils.logger import setup_logger

# Placeholder: replace with your own TNG API key (https://www.tng-project.org/users/profile/).
API_KEY = '<YOUR_TNG_API_KEY>'


@hydra.main(version_base="1.3", config_path="configs", config_name="generate_data")
def download_tng_hsc(config):
    logger = setup_logger('Download')
    
    
    data_save_path = Path(config.inverse_problem.dataset.source.data_path) / str(config.inverse_problem.dataset.source.snapshot) / 'skirt_images_hsc_idealized'
    data_save_path.mkdir(parents=True, exist_ok=True)
    
    url = f"https://www.tng-project.org/api/TNG50-1/files/skirt_images_hsc_idealized_v0_{config.inverse_problem.dataset.source.snapshot}/"
    
    try:
        response = requests.get(url, headers={"API-Key": API_KEY})
        response.raise_for_status()  
        data = response.json()
        urls = data['files']
    except:
        logger.error(f"Failed to download {url}")


    for url in urls:
        for view in range(4):
            url_splited = url.split('/')
            url_splited[6] = str(config.inverse_problem.dataset.source.snapshot)
            url_splited[10] = f'skirt_images_hsc_idealized_v{view}.fits'
            url = '/'.join(url_splited)
            subprocess.run(f'wget --header="API-Key: {API_KEY}" -O {data_save_path}/{url_splited[8]}_v{view}.fits "{url}"', shell=True)


if __name__ == '__main__':
    download_tng_hsc()
    
    
