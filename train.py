import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO



def load_data():

    print("Loading dataset...")

    #download the dataset
    url = "https://archive.ics.uci.edu/static/public/440/sgemm+gpu+kernel+performance.zip"

    with urlopen(url) as response:
        with ZipFile(BytesIO(response.read())) as archive:
            with archive.open("sgemm_product.csv") as file:
                df = pd.read_csv(file)
    return df


def train_model(df):

    print("Training Random Forest...")

    #create the target variable
    run =  ["Run1 (ms)", "Run2 (ms)", "Run3 (ms)" , "Run4 (ms)" ]
    df["target"] = df[run].mean(axis=1)

    #features
    features = [
        "MWG", "NWG", "KWG",
        "MDIMC", "NDIMC",
        "MDIMA", "NDIMB",
        "KWI",
        "VWM", "VWN",
        "STRM", "STRN",
        "SA", "SB"
    ]

    #x and y for training
    X = df[features]
    y = df["target"]

    #model training
    model = RandomForestRegressor(
        bootstrap=False,
        max_features=0.75,
        max_depth=25,
        min_samples_leaf=1,
        min_samples_split=2,
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X,y)

    return model



#save model
def save_model(model, output_f):

    print("Saving model...")

    with open(output_f, 'wb') as f_out:
        pickle.dump(model, f_out)

def main():
    df = load_data()
    model = train_model(df)
    save_model(model, "model.bin")
    print('Model saved to model.bin')

if __name__ == "__main__":
    main()