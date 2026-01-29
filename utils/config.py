'''
存储全局变量
'''
# 环境 Windows, WSL, Ubuntu, AutoDL, Git
system = 'Git'

if system == 'Windows':
    sys_root = 'G:'
    backup_root = 'G:/backup'
elif system == 'WSL':
    sys_root = '/mnt/dataset'
    backup_root = '/mnt/f/Dataset'
elif system == 'Ubuntu':
    sys_root = '/media/ubuntu/e/zhouyiqing'
    backup_root = '/media/ubuntu/e/zhouyiqing/backup'
elif system == 'AutoDL':
    sys_root = '/root/autodl-fs'
    backup_root = '/root/autodl-fs/backup'
elif system == 'Git':
    sys_root = './data'
    backup_root = './data/backup'
