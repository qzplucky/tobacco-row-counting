import os


class saver:
    def __init__(self, **kwargs):
        """
        初始化 saver 类实例。

        :param kwargs: 包含保存相关的参数，例如结果文件路径等。
        """
        # 获取结果文件路径，若未提供则使用默认值 'session_results.txt'
        self.result_file = kwargs.get('result_file', 'session_results.txt')
        # 确保保存结果文件的目录存在
        result_dir = os.path.dirname(self.result_file)
        if result_dir and not os.path.exists(result_dir):
            os.makedirs(result_dir)

    def get_result_file(self):
        """
        获取结果文件的路径。

        :return: 结果文件的路径。
        """
        return self.result_file

    def save_results(self, text_to_store):
        """
        将训练信息保存到结果文件中。

        :param text_to_store: 包含训练信息的字典。
        :return: 保存成功的提示信息。
        """
        try:
            # 以追加模式打开结果文件
            with open(self.result_file, 'a', encoding='utf-8') as f:
                # 写入字典中的键值对
                for key, value in text_to_store.items():
                    f.write(f'{key}: {value}\n')
                # 写入分隔线以便区分不同训练结果
                f.write('-' * 50 + '\n')
            return f"Results successfully saved to {self.result_file}"
        except Exception as e:
            return f"Error saving results to {self.result_file}: {str(e)}"