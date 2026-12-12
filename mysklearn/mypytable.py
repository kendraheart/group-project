import copy
import csv
from tabulate import tabulate

class MyPyTable:
    """Represents a 2D table of data with column names.

    Attributes:
        column_names (list of str): M column names
        data (list of list of obj): 2D data structure storing mixed type data.
            There are N rows by M columns.
    """

    def __init__(self, column_names=None, data=None):
        """Initializer for MyPyTable.

        Parameters:
            column_names (list of str): initial M column names (None if empty)
            data (list of list of obj): initial table data in shape NxM (None if empty)
        """
        if column_names is None:
            column_names = []
        self.column_names = copy.deepcopy(column_names)
        if data is None:
            data = []
        self.data = copy.deepcopy(data)

    def pretty_print(self):
        """Prints the table in a nicely formatted grid structure."""
        print(tabulate(self.data, headers=self.column_names))

    def get_shape(self):
        """Computes the dimension of the table (N x M).

        Returns:
            tuple: (N, M) where N is number of rows and M is number of columns
        """
        return len(self.data), len(self.column_names)

    def get_column(self, col_identifier, include_missing_values=True):
        """Extracts a column from the table data as a list.

        Parameters:
            col_identifier (str or int): string for a column name or int
                for a column index
            include_missing_values (bool): True if missing values ("NA")
                should be included in the column, False otherwise.

        Returns:
            list of obj: 1D list of values in the column

        Raises:
            ValueError: if col_identifier is invalid
        """

        if isinstance(col_identifier, str):
            try:
                col_index = self.column_names.index(col_identifier)
            except ValueError:
                raise ValueError
        elif isinstance(col_identifier, int):
            if col_identifier < 0 or col_identifier >= len(self.column_names):
                raise ValueError
            col_index = col_identifier
        else:
            raise ValueError
            

        result = []
        for row in self.data:
            val = row[col_index]
            if val == "NA" and include_missing_values == False:
                continue
            result.append(val)
        return result




    def convert_to_numeric(self):
        """Try to convert each value in the table to a numeric type (float).

        Notes:
            Leaves values as-is that cannot be converted to numeric.
        """
        for row in self.data:
            for i in range(len(row)):
                try: row[i] = float(row[i])
                except ValueError: pass


    def drop_rows(self, row_indexes_to_drop):
        """Remove rows from the table data.

        Parameters:
            row_indexes_to_drop (list of int): list of row indexes to remove from the table data.
        """
        new_list = []
        for idx in range(len(self.data)):
            if idx not in row_indexes_to_drop:
                new_list.append(self.data[idx])
        self.data = new_list
        

    def load_from_file(self, filename):
        """Load column names and data from a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to open and load the contents of.

        Returns:
            MyPyTable: returns self so the caller can write code like
                table = MyPyTable().load_from_file(fname)

        Notes:
            Uses the csv module.
            First row of CSV file is assumed to be the header.
            Calls convert_to_numeric() after load.
        """
        with open(filename, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            self.column_names = next(reader)
            self.data = [row for row in reader]
            self.convert_to_numeric()
        return self


    def save_to_file(self, filename):
        """Save column names and data to a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to save the contents to.

        Notes:
            Uses the csv module.
        """
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(self.column_names)
            writer.writerows(self.data)   
        

    def find_duplicates(self, key_column_names):
        """Returns a list of indexes representing duplicate rows.
        Rows are identified uniquely based on key_column_names.

        Parameters:
            key_column_names (list of str): column names to use as row keys.

        Returns:
            list of int: list of indexes of duplicate rows found

        Notes:
            Subsequent occurrence(s) of a row are considered the duplicate(s).
            The first instance of a row is not considered a duplicate.
        """
        key_indexes = []
        for k in key_column_names:
            key_indexes.append(self.column_names.index(k))

        seen = set()
        duplicates = []

        for idx, row in enumerate(self.data):
            parts = []
            for i in key_indexes:
                parts.append(row[i])
                key = tuple(parts)
            if key in seen:
                duplicates.append(idx)
            else:
                seen.add(key)       
        return duplicates


    def remove_rows_with_missing_values(self):
        """Remove rows from the table data that contain a missing value ("NA")."""
        new_list = []
        for row in self.data:
            if "NA" not in row:
                new_list.append(row)
        self.data = new_list


    def replace_missing_values_with_column_average(self, col_name):
        """For columns with continuous data, fill missing values in a column
        by the column's original average.

        Parameters:
            col_name (str): name of column to fill with the original average (of the column).
        """
        col_idx = self.column_names.index(col_name)
        sum = 0
        count = 0
        for row in self.data:
            if row[col_idx] != "NA": 
                sum += row[col_idx]
                count += 1
        avg = sum / count

        for row in self.data: 
            if row[col_idx] == "NA":
                row[col_idx] = avg

   
    def compute_summary_statistics(self, col_names):
        """Calculates summary stats for this MyPyTable and stores the stats in a new MyPyTable.
            min: minimum of the column
            max: maximum of the column
            mid: mid-value (AKA mid-range) of the column
            avg: mean of the column
            median: median of the column

        Parameters:
            col_names (list of str): names of the numeric columns to compute summary stats for.

        Returns:
            MyPyTable: stores the summary stats computed. The column names and their order
                is as follows: ["attribute", "min", "max", "mid", "avg", "median"]

        Notes:
            Missing values in the columns to compute summary stats
            should be ignored.
            Assumes col_names only contains the names of columns with numeric data.
        """
        header = ["attribute", "min", "max", "mid", "avg", "median"]
        if len(self.data) == 0:
            return MyPyTable(header, [])
        result = []
        for col in col_names:
            vals = self.get_column(col, False)
            mn = min(vals)
            mx = max(vals)
            mid = (mn + mx) / 2
            avg = sum(vals) / len(vals)
            s = sorted(vals)
            n = len(s)
            mid_idx = n // 2
            if n % 2 == 0:
                median = (s[mid_idx - 1] + s[mid_idx]) / 2
            else:
                median = s[mid_idx]
            result.append([col, mn, mx, mid, avg, median])
        return MyPyTable(header, result)


    def perform_inner_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable inner joined
        with other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the inner joined table.
        """

        left_keys = []
        for k in key_column_names:
            left_keys.append(self.column_names.index(k))
        right_keys = []
        for k in key_column_names:
            right_keys.append(other_table.column_names.index(k))

        new_header = []
        for c in self.column_names:
            new_header.append(c)
        for c in other_table.column_names:
            if c not in key_column_names:
                new_header.append(c)
            new_data = []
        for l_row in self.data:
            l_parts = []
            for i in left_keys:
                l_parts.append(l_row[i])
            l_key = tuple(l_parts)
            for r_row in other_table.data:
                r_parts = []
                for i in right_keys:
                    r_parts.append(r_row[i])
                r_key = tuple(r_parts)
                if l_key == r_key:
                    combined = []
                    for v in l_row:
                        combined.append(v)
                    for j in range(len(r_row)):
                        if other_table.column_names[j] not in key_column_names:
                            combined.append(r_row[j])
                    new_data.append(combined)       

        return MyPyTable(new_header, new_data)
    

    def perform_full_outer_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable fully outer joined with
        other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the fully outer joined table.

        Notes:
            Pads attributes with missing values with "NA".
        """
        inner = self.perform_inner_join(other_table, key_column_names)
        new_header = inner.column_names
        new_data = []

        for combined in inner.data:
                    new_data.append(combined)

        left_keys = []
        for k in key_column_names:
            left_keys.append(self.column_names.index(k))

        right_keys = []
        for k in key_column_names:
            right_keys.append(other_table.column_names.index(k))

        left_key_set = set()
        for l_row in self.data:
            l_parts = []
            for i in left_keys:
                l_parts.append(l_row[i])
            l_key = tuple(l_parts)
            left_key_set.add(l_key)

        right_key_set = set()
        for r_row in other_table.data:
            r_parts = []
            for i in right_keys:
                r_parts.append(r_row[i])
            r_key = tuple(r_parts)
            right_key_set.add(r_key)

        for l_row in self.data:
            l_parts = []
            for i in left_keys:
                l_parts.append(l_row[i])
            l_key = tuple(l_parts)
            if l_key not in right_key_set:
                combined = []
                for v in l_row:
                    combined.append(v)
                for c in other_table.column_names:
                    if c not in key_column_names:
                        combined.append("NA")
                new_data.append(combined)

        for r_row in other_table.data:
            r_parts = []
            for i in right_keys:
                r_parts.append(r_row[i])
            r_key = tuple(r_parts)
            if r_key not in left_key_set:
                combined = []
                for c in self.column_names:
                    if c in key_column_names:
                        rk = other_table.column_names.index(c)
                        combined.append(r_row[rk])
                    else:
                        combined.append("NA")
                for j in range(len(r_row)):
                    if other_table.column_names[j] not in key_column_names:
                        combined.append(r_row[j])
                new_data.append(combined)

        return MyPyTable(new_header, new_data)

            

