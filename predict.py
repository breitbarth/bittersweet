import argparse
import errno
import os


MODEL_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'bittersweet', 'models')
BITTER_MODEL = os.path.join(MODEL_DIR, 'bitter_chemopy_rf_boruta.p')
BITTER_FEATURES = os.path.join(MODEL_DIR, 'bitter_chemopy_boruta_features.p')
SWEET_MODEL = os.path.join(MODEL_DIR, 'sweet_chemopy_rf_boruta.p')
SWEET_FEATURES = os.path.join(MODEL_DIR, 'sweet_chemopy_boruta_features.p')


def get_prediction(f, dtype):
    from bittersweet.model import Model
    from bittersweet.properties import get_chemopy_props_from_smilesfile
    import pandas as pd

    if dtype == 'smiles':
        data = get_chemopy_props_from_smilesfile(f)
    else:
        raise Exception("{} is not a valid molecular format".format(dtype))

    # Convert to dataframe
    data = pd.DataFrame(data)

    # Find null rows
    null_values = data.isnull().sum(axis=1)
    null_rows = data.loc[null_values > 0]

    # Drop null rows
    data = data.loc[null_values == 0]

    # Generate prediction
    model = Model(BITTER_MODEL, BITTER_FEATURES,
                  SWEET_MODEL, SWEET_FEATURES)
    bitter_taste, bitter_prob, sweet_taste, sweet_prob = model.predict(data)

    data['bitter_taste'] = bitter_taste
    data['bitter_prob'] = bitter_prob[:, 1]

    data['sweet_taste'] = sweet_taste
    data['sweet_prob'] = sweet_prob[:, 1]

    return data, null_rows['name'].tolist()


def main():
    parser = argparse.ArgumentParser(description="Predict bitter and sweet taste from a SMILES file.")
    parser.add_argument("input", help="Headerless input file with an identifier and SMILES string per row")
    parser.add_argument("dtype", choices=["smiles"], help="Input format")
    parser.add_argument("output", help="Directory for output.csv (created if needed)")
    args = parser.parse_args()
    if not os.path.isfile(args.input):
        parser.error("input file does not exist or is not a regular file: {}".format(args.input))

    try:
        os.makedirs(args.output)
    except OSError as error:
        if error.errno != errno.EEXIST or not os.path.isdir(args.output):
            parser.error("cannot create output directory '{}': {}".format(args.output, error))

    data, not_predicted = get_prediction(args.input, args.dtype)
    data.to_csv(os.path.join(args.output, 'output.csv'), encoding='utf-8')
    if not_predicted:
        with open(os.path.join(args.output, 'not_predicted.txt'), 'w') as f:
            for item in not_predicted:
                f.write("{}\n".format(item))


if __name__ == "__main__":
    main()
